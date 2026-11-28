// ERNIE DSpark drafter binding (include/strix/ernie/dspark_forward.hpp) on a synthetic deterministic target: the tap mean,
// the Markov readout order, the accept rule, the committed-context order, and the whole shared speculation loop
// (ParallelBlockDrafter + BlockDrafter + BlockSpeculator) emitting exactly the plain greedy ids whatever the drafter gets right.
#include "strix/ernie/draft.hpp"
#include "strix/ernie/dspark_forward.hpp"
#include "strix/spec/block_drafter.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {
namespace ds = strix::ernie::dspark;
namespace sp = strix::spec;

#define DS_CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); std::exit(1); } } while (0)

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}
// The synthetic target: the greedy token after token `t` fed at position `p`.
std::uint32_t next_token(std::uint64_t t, std::uint64_t p) { return static_cast<std::uint32_t>(mix(t * 131ULL + p) % 50000U); }

void test_taps() {
    std::vector<float> streams(std::size_t{ds::kStreams} * ds::kHidden), out(ds::kHidden);
    for (unsigned s = 0; s < ds::kStreams; ++s)
        for (unsigned i = 0; i < ds::kHidden; ++i)
            streams[std::size_t{s} * ds::kHidden + i] = float(s + 1U) * (1.0F + float(i) * 1.0e-3F);
    ds::tap_mean_bf16(streams, out);
    DS_CHECK(out[0] == 2.5F, "mean of row 0 is %.9g", double(out[0]));
    for (unsigned i = 0; i < ds::kHidden; ++i) {
        const float exact = 2.5F * (1.0F + float(i) * 1.0e-3F);
        DS_CHECK(std::fabs(out[i] - exact) <= std::fabs(exact) * 0.00391F, "tap %u", i);  // 2^-8
        std::uint32_t bits;
        std::memcpy(&bits, &out[i], sizeof bits);
        DS_CHECK((bits & 0xFFFFU) == 0U, "tap %u is not BF16-valued", i);
    }
}

void test_readout_order() {
    const std::array<unsigned, 4> rows{0, 1, 2, 3};
    std::vector<std::pair<unsigned, std::uint32_t>> seen;
    std::vector<std::uint32_t> out;
    ds::markov_readout(77U, rows, [&](unsigned row, std::uint32_t prev) {
        seen.emplace_back(row, prev);
        return 100U + row;
    }, out);
    DS_CHECK(out == (std::vector<std::uint32_t>{100, 101, 102, 103}), "readout ids");
    const std::vector<std::pair<unsigned, std::uint32_t>> want{{0, 77}, {1, 100}, {2, 101}, {3, 102}};
    DS_CHECK(seen == want, "each row sees the previous pick, row 0 sees the anchor");
}

void test_accept_rule() {
    const std::vector<std::uint32_t> p{5, 6, 7};
    DS_CHECK(ds::emitted_after_verify(p, std::vector<std::uint32_t>{5, 6, 7, 8}) == (std::vector<std::uint32_t>{5, 6, 7, 8}), "all");
    DS_CHECK(ds::emitted_after_verify(p, std::vector<std::uint32_t>{5, 9, 7, 8}) == (std::vector<std::uint32_t>{5, 9}), "mid");
    DS_CHECK(ds::emitted_after_verify(p, std::vector<std::uint32_t>{4, 6, 7, 8}) == (std::vector<std::uint32_t>{4}), "first");
    bool threw = false;
    try {
        (void)ds::emitted_after_verify(p, std::vector<std::uint32_t>{5, 6});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    DS_CHECK(threw, "picks per row");
}

// A device that knows the target and is wrong on some rows; checks the context contract of the binding.
struct FakeDevice {
    unsigned context = 0, wrong_modulus = 3;
    std::uint64_t anchor_pos = 0;
    std::uint64_t blocks = 0;
    void append_context(std::span<const float> taps, unsigned rows, unsigned first) {
        DS_CHECK(first == context, "context append at %u, have %u", first, context);
        DS_CHECK(taps.size() == std::size_t{rows} * ds::kTapWidth, "tap rows");
        for (unsigned r = 0; r < rows; ++r)
            DS_CHECK(taps[std::size_t{r} * ds::kTapWidth] == float(first + r), "tap of row %u", first + r);
        context += rows;
    }
    void run_block(std::span<const std::uint32_t> ids, unsigned anchor) {
        DS_CHECK(anchor == context, "block at %u with %u context rows", anchor, context);
        DS_CHECK(ids.size() == 7U, "block rows %zu", ids.size());
        for (std::size_t i = 1; i < ids.size(); ++i) DS_CHECK(ids[i] == 1024U, "fill id");
        anchor_pos = anchor;
        ++blocks;
    }
    std::uint32_t select(unsigned row, std::uint32_t prev) {
        const auto right = next_token(prev, anchor_pos + row);
        return mix(anchor_pos * 31ULL + row) % wrong_modulus == 0U ? right + 1U : right;
    }
};

struct Target final : sp::VerifyTarget {
    ds::BlockForwardBinding<FakeDevice>& binding;
    std::uint64_t position;
    std::vector<std::uint32_t> last;
    std::uint64_t rows_run = 0;
    Target(ds::BlockForwardBinding<FakeDevice>& b, std::uint64_t pos) : binding(b), position(pos) {}
    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        DS_CHECK(tokens.size() <= 8U, "verify rows");
        greedy.clear();
        for (std::size_t i = 0; i < tokens.size(); ++i) greedy.push_back(next_token(tokens[i], position + i));
        last.assign(tokens.begin(), tokens.end());
        rows_run += tokens.size();
    }
    void commit(std::uint32_t k) override {
        std::vector<float> taps(std::size_t{k} * ds::kTapWidth);
        for (std::uint32_t r = 0; r < k; ++r) taps[std::size_t{r} * ds::kTapWidth] = float(position + r);
        binding.committed(taps, k, static_cast<unsigned>(position));
        position += k;
    }
};

constexpr std::uint32_t kGenerate = 60;

std::vector<std::uint32_t> run_spec(unsigned wrong_modulus, std::uint64_t& rows_run, std::uint64_t& blocks) {
    const std::vector<std::uint32_t> prompt{11, 22, 33, 44, 55, 66, 77, 88, 99, 12, 13, 14};
    FakeDevice device;
    device.wrong_modulus = wrong_modulus;
    const auto policy = strix::ernie::dspark_block_policy;
    ds::BlockForwardBinding<FakeDevice> binding(device, policy, 127U);
    // prefill: the prompt rows verified and committed as one pass, the last row's pick is the first anchor
    std::vector<float> taps(prompt.size() * ds::kTapWidth);
    for (std::size_t r = 0; r < prompt.size(); ++r) taps[r * ds::kTapWidth] = float(r);
    binding.committed(taps, static_cast<unsigned>(prompt.size()), 0U);
    std::vector<std::uint32_t> out{next_token(prompt.back(), prompt.size() - 1U)};
    ds::GuardedChain<FakeDevice> pbd(policy, binding);
    sp::BlockConfig base;
    base.max_block = 8;
    base.arbiter.windows.clear();
    for (std::uint32_t w = 1; w <= 8; ++w) base.arbiter.windows.push_back(w);
    sp::BlockDrafter drafter(sp::parallel_block_config(policy, 25.0, base), &pbd);
    for (std::uint32_t r = 1; r <= 8; ++r) drafter.seed_verify_ms(r, 50.0 + 10.0 * double(r));
    Target target(binding, prompt.size());
    drafter.commit(prompt);
    drafter.commit(std::span<const std::uint32_t>(out.data(), 1));
    pbd.start(out[0], prompt.size());
    sp::BlockSpeculator speculator(drafter, target);
    speculator.start(out[0]);
    while (out.size() < kGenerate) {
        sp::StepParams params;
        params.remaining = kGenerate - static_cast<std::uint32_t>(out.size());
        params.max_rows = 8;
        params.context = prompt.size() + out.size() - 1U;
        const auto record = speculator.step(out, params);
        DS_CHECK(record.emitted >= 1U, "no progress");
        DS_CHECK(target.position + 1U == prompt.size() + out.size(), "committed %llu emitted %zu",
                 static_cast<unsigned long long>(target.position), out.size());
        DS_CHECK(binding.committed_rows() == target.position, "context follows the commits");
    }
    out.resize(kGenerate);
    rows_run = target.rows_run;
    blocks = device.blocks;
    return out;
}

void test_loop_equals_plain() {
    std::vector<std::uint32_t> plain{next_token(14, 11)};
    for (std::uint64_t p = 12; plain.size() < kGenerate; ++p) plain.push_back(next_token(plain.back(), p));
    for (const unsigned modulus : {1U, 2U, 3U, 7U, 1000000U}) {  // 1: always wrong; 1e6: (almost) always right
        std::uint64_t rows = 0, blocks = 0;
        const auto spec_ids = run_spec(modulus, rows, blocks);
        DS_CHECK(spec_ids == plain, "modulus %u: speculative ids differ from plain greedy", modulus);
        std::printf("wrong_modulus=%u blocks=%llu verify_rows=%llu emitted=%u\n", modulus,
                    static_cast<unsigned long long>(blocks), static_cast<unsigned long long>(rows), kGenerate);
        if (modulus == 1000000U) DS_CHECK(blocks > 0U, "a right drafter must be used");
    }
}

void test_declaration() {
    namespace e = strix::ernie;
    DS_CHECK(e::dspark_block_policy.block == 7U && e::dspark_block_policy.anchor_proposes, "block policy");
    DS_CHECK(sp::max_drafts(e::dspark_block_policy, 0U) == 7U, "seven proposals");
    DS_CHECK(e::dspark_taps[0] == 40 && e::dspark_taps[1] == 41 && e::dspark_taps[2] == 42, "taps");
    DS_CHECK(e::dspark_block_policy.fill_token == 1024U, "noise token");
}
}  // namespace

int main() {
    test_declaration();
    test_taps();
    test_readout_order();
    test_accept_rule();
    test_loop_equals_plain();
    std::puts("ernie dspark tests OK");
    return 0;
}
