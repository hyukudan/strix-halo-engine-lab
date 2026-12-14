// ERNIE DSpark on the shared DSpark binding (include/strix/spec/dspark_block_forward.hpp) on a synthetic deterministic target: the tap mean,
// the Markov readout order, the accept rule, the committed-context order, and the whole shared speculation loop
// (ParallelBlockDrafter + BlockDrafter + BlockSpeculator) emitting exactly the plain greedy ids whatever the drafter gets right,
// and the lane form (draft_lanes, strix/ernie/dspark_lanes.hpp) giving every lane its one-lane proposals, and the device
// candidate chain hooks (chain_lanes / markov_chain) taking over or falling back lane by lane.
#include "strix/ernie/draft.hpp"
#include "strix/ernie/dspark_lanes.hpp"
#include "strix/spec/dspark/dspark_block_forward.hpp"
#include "strix/spec/block/block_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {
namespace ds = strix::spec::dspark;
constexpr unsigned kHidden = 4096U, kStreams = 4U, kTapWidth = 3U * kHidden;  // ERNIE tap shape
namespace sp = strix::spec;
namespace ernie_lanes = strix::ernie::dspark_lanes;

#define DS_CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); std::exit(1); } } while (0)

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}
// The synthetic target: the greedy token after token `t` fed at position `p`.
std::uint32_t next_token(std::uint64_t t, std::uint64_t p) { return static_cast<std::uint32_t>(mix(t * 131ULL + p) % 50000U); }

void test_taps() {
    std::vector<float> streams(std::size_t{kStreams} * kHidden), out(kHidden);
    for (unsigned s = 0; s < kStreams; ++s)
        for (unsigned i = 0; i < kHidden; ++i)
            streams[std::size_t{s} * kHidden + i] = float(s + 1U) * (1.0F + float(i) * 1.0e-3F);
    ds::tap_mean_bf16(streams, kStreams, out);
    DS_CHECK(out[0] == 2.5F, "mean of row 0 is %.9g", double(out[0]));
    for (unsigned i = 0; i < kHidden; ++i) {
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

// A device that knows the target and is wrong on some rows; checks the context contract of the binding.
struct FakeDevice {
    unsigned context = 0, wrong_modulus = 3;
    std::uint64_t anchor_pos = 0;
    std::uint64_t blocks = 0;
    std::vector<float> slots = std::vector<float>(std::size_t{127} * kTapWidth, -1.0F);  // device tap slots by position
    void write_tap(unsigned position) { slots[std::size_t{position} * kTapWidth] = float(position); }
    void append_context(unsigned first, unsigned rows) {
        DS_CHECK(first == context, "context append at %u, have %u", first, context);
        for (unsigned r = 0; r < rows; ++r)
            DS_CHECK(slots[std::size_t{first + r} * kTapWidth] == float(first + r), "tap slot of row %u", first + r);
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
    FakeDevice& device;
    std::uint64_t position;
    std::vector<std::uint32_t> last;
    std::uint64_t rows_run = 0;
    Target(ds::BlockForwardBinding<FakeDevice>& b, FakeDevice& d, std::uint64_t pos) : binding(b), device(d), position(pos) {}
    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        DS_CHECK(tokens.size() <= 8U, "verify rows");
        greedy.clear();
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            greedy.push_back(next_token(tokens[i], position + i));
            if (position + i < 127U) device.write_tap(static_cast<unsigned>(position + i));  // taps written provisionally
        }
        last.assign(tokens.begin(), tokens.end());
        rows_run += tokens.size();
    }
    void commit(std::uint32_t k) override {
        if (position + k <= 127U) binding.committed(k, static_cast<unsigned>(position));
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
    for (unsigned r = 0; r < prompt.size(); ++r) device.write_tap(r);
    binding.committed(static_cast<unsigned>(prompt.size()), 0U);
    std::vector<std::uint32_t> out{next_token(prompt.back(), prompt.size() - 1U)};
    sp::ParallelBlockDrafter pbd(policy, binding);
    sp::BlockConfig base;
    base.max_block = 8;
    base.arbiter.windows.clear();
    for (std::uint32_t w = 1; w <= 8; ++w) base.arbiter.windows.push_back(w);
    sp::BlockDrafter drafter(sp::parallel_block_config(policy, 25.0, base), &pbd);
    for (std::uint32_t r = 1; r <= 8; ++r) drafter.seed_verify_ms(r, 50.0 + 10.0 * double(r));
    Target target(binding, device, prompt.size());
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

// draft_lanes (strix/ernie/dspark_lanes.hpp): the proposals of several lanes in shared block passes equal each lane's
// one-lane proposals (the hooks' ParallelBlockDrafter over the lane's BlockForwardBinding) for C1 / C2 / C4 / C8 at any
// number of lanes per pass, every lane's committed context reaches only its own rings, and a pass runs only the lanes
// it was given. The fake device's block result depends on the lane's projected context, its anchor position, its block
// ids and its anchor row, and each Markov pick on (that result, the row, the previous pick): a lane read from another
// lane's block, ring or chain, or out of row order, changes the ids.
struct LaneDevice {
    explicit LaneDevice(unsigned slots, unsigned per_pass = 1U)
        : per_pass_(per_pass), taps(slots, std::vector<std::uint64_t>(127U, 0U)), rings(slots) {}
    unsigned per_pass_, active = 0;
    std::vector<std::vector<std::uint64_t>> taps;   // [slot][position]: the target's tap rows (device slots)
    std::vector<std::vector<std::uint64_t>> rings;  // [slot]: the rows projected into the lane's draft rings
    std::vector<std::uint64_t> blocks;              // the last pass: one block state per lane
    std::span<const float> embedding;               // the one-lane form's anchor row (the binding's embedding swap)
    std::uint64_t run_block_calls = 0, run_lanes_calls = 0, select_calls = 0, widest_pass = 0, appended = 0;

    [[nodiscard]] unsigned pass_lanes() const { return per_pass_; }
    void select_slot(unsigned slot) { active = slot; }
    void append_context(unsigned first, unsigned rows) {
        auto& ring = rings.at(active);
        DS_CHECK(first == ring.size(), "slot %u: context append at %u, have %zu", active, first, ring.size());
        for (unsigned r = 0; r < rows; ++r) ring.push_back(taps.at(active).at(first + r));
        appended += rows;
    }
    std::uint64_t block_state(unsigned slot, std::span<const std::uint32_t> ids, unsigned anchor,
                              std::span<const float> row) const {
        const auto& ring = rings.at(slot);
        DS_CHECK(anchor == ring.size(), "slot %u: block at %u with %zu context rows", slot, anchor, ring.size());
        DS_CHECK(ids.size() == 7U && row.size() == 2U, "block shape");
        std::uint64_t h = mix(anchor + 1ULL);
        for (const auto v : ring) h = mix(h ^ v);
        for (const auto id : ids) h = mix(h * 31ULL + id);
        return mix(h ^ static_cast<std::uint64_t>(row[0]) ^ (static_cast<std::uint64_t>(row[1]) << 20U));
    }
    static std::uint32_t pick(std::uint64_t state, unsigned row, std::uint32_t prev) {
        return static_cast<std::uint32_t>(mix(state + row * 0x9e3779b97f4a7c15ULL + prev) % 50000U);
    }
    // the one-lane form (BlockForwardBinding::forward)
    void run_block(std::span<const std::uint32_t> ids, unsigned anchor) {
        ++run_block_calls;
        blocks.assign(1U, block_state(active, ids, anchor, embedding));
    }
    std::uint32_t select(unsigned row, std::uint32_t prev) {
        ++select_calls;
        return pick(blocks.at(0), row, prev);
    }
    // the lane form
    void run_lanes(std::span<const ernie_lanes::LaneBlock> lanes) {
        DS_CHECK(!lanes.empty() && lanes.size() <= per_pass_, "pass of %zu lanes, %u per pass", lanes.size(), per_pass_);
        ++run_lanes_calls;
        widest_pass = std::max<std::uint64_t>(widest_pass, lanes.size());
        blocks.clear();
        for (const auto& lane : lanes) blocks.push_back(block_state(lane.slot, lane.ids, lane.anchor_position, lane.anchor_row));
    }
    void select_lanes(std::span<const unsigned> which, unsigned row, std::span<const std::uint32_t> prev,
                      std::span<std::uint32_t> out) {
        ++select_calls;
        DS_CHECK(!which.empty() && which.size() == prev.size() && which.size() == out.size(), "select shape");
        for (std::size_t i = 0; i < which.size(); ++i) out[i] = pick(blocks.at(which[i]), row, prev[i]);
    }
};

using LaneBinding = ds::BlockForwardBinding<LaneDevice>;

struct LaneRig {
    LaneRig(unsigned slots, unsigned per_pass) : device(slots, per_pass) {
        bindings.reserve(slots);
        for (unsigned s = 0; s < slots; ++s) bindings.emplace_back(device, strix::ernie::dspark_block_policy, 127U);
    }
    LaneDevice device;
    std::vector<LaneBinding> bindings;
    // The target commits `rows` rows of lane `slot` (tap rows written first, as the follower's observer does).
    void commit(unsigned slot, unsigned rows, std::uint64_t seed) {
        const auto first = bindings[slot].committed_rows();
        for (unsigned r = 0; r < rows; ++r) device.taps[slot][first + r] = mix(seed * 977ULL + slot * 131ULL + first + r);
        bindings[slot].committed(rows, first);
    }
};

void test_lanes_equal_one_lane() {
    const auto policy = strix::ernie::dspark_block_policy;
    for (const unsigned lanes : {1U, 2U, 4U, 8U}) {
        for (const unsigned per_pass : {1U, 2U, 3U, 8U}) {
            LaneRig one(lanes, 1U), many(lanes, per_pass);
            ernie_lanes::Scratch scratch;
            std::uint64_t drafting_total = 0, passes_total = 0, most_drafting = 0;
            for (unsigned round = 0; round < 6U; ++round) {
                // every lane commits a different number of rows (prompt, then 1..4 per round); some lanes skip a round
                for (unsigned s = 0; s < lanes; ++s) {
                    const unsigned rows = round == 0U ? 5U + 3U * s : 1U + (s + round) % 4U;
                    one.commit(s, rows, round);
                    many.commit(s, rows, round);
                }
                std::vector<std::vector<float>> rows(lanes, std::vector<float>(2U));
                std::vector<std::vector<std::uint32_t>> want(lanes), got(lanes);
                std::vector<ernie_lanes::LaneRequest> requests;
                for (unsigned s = 0; s < lanes; ++s) {
                    const auto anchor = static_cast<std::uint32_t>(mix(round * 7ULL + s) % 50000U);
                    rows[s] = {float(anchor % 4096U), float((s + 1U) * (round + 3U))};
                    // depth 0..7: a lane with nothing to draft is skipped by both forms
                    const unsigned k = (s * 3U + round) % 8U;
                    const auto position = one.bindings[s].committed_rows();
                    if (k != 0U) {  // the one-lane form of the follower hook: select the slot, swap the row, draft
                        one.device.select_slot(s);
                        one.device.embedding = rows[s];
                        sp::ParallelBlockDrafter drafter(policy, one.bindings[s]);
                        drafter.start(anchor, position);
                        drafter.draft({}, k, want[s]);
                        DS_CHECK(want[s].size() == k, "one-lane width");
                    }
                    got[s].assign(k, 0xffffffffU);
                    requests.push_back({s, anchor, position, rows[s], got[s]});
                    drafting_total += k != 0U ? 1U : 0U;
                }
                // request order rotates as the round budget does
                std::rotate(requests.begin(), requests.begin() + static_cast<std::ptrdiff_t>(round % lanes), requests.end());
                const auto before = many.device.run_lanes_calls;
                ernie_lanes::forward_lanes(many.device, policy, std::span<const ernie_lanes::LaneRequest>(requests),
                                           [&](unsigned slot) -> LaneBinding& { return many.bindings[slot]; }, scratch);
                const auto drafting = static_cast<std::size_t>(std::count_if(requests.begin(), requests.end(),
                    [](const ernie_lanes::LaneRequest& r) { return !r.ids.empty(); }));
                DS_CHECK(many.device.run_lanes_calls - before == ernie_lanes::passes(drafting, per_pass),
                         "C%u per_pass %u round %u: %llu passes for %zu drafting lanes", lanes, per_pass, round,
                         static_cast<unsigned long long>(many.device.run_lanes_calls - before), drafting);
                passes_total += many.device.run_lanes_calls - before;
                most_drafting = std::max<std::uint64_t>(most_drafting, drafting);
                for (unsigned s = 0; s < lanes; ++s) {
                    DS_CHECK(got[s] == want[s], "C%u per_pass %u round %u lane %u: lane-pass ids differ from one-lane ids",
                             lanes, per_pass, round, s);
                    DS_CHECK(many.device.rings[s] == one.device.rings[s], "lane %u context rings", s);
                    DS_CHECK(many.bindings[s].committed_rows() == one.bindings[s].committed_rows() &&
                             many.bindings[s].pending_rows() == one.bindings[s].pending_rows(), "lane %u frontier", s);
                }
            }
            DS_CHECK(many.device.run_block_calls == 0U, "the lane form never runs the one-lane pass");
            DS_CHECK(many.device.widest_pass == std::min<std::uint64_t>(per_pass, most_drafting),
                     "C%u per_pass %u: widest pass %llu", lanes, per_pass,
                     static_cast<unsigned long long>(many.device.widest_pass));
            DS_CHECK(many.device.appended == one.device.appended, "the same context rows were projected");
            if (lanes >= 2U && per_pass >= 2U)
                DS_CHECK(passes_total < drafting_total, "C%u per_pass %u: lanes shared passes (%llu passes, %llu lane drafts)",
                         lanes, per_pass, static_cast<unsigned long long>(passes_total),
                         static_cast<unsigned long long>(drafting_total));
        }
    }
    std::printf("draft_lanes: lane-pass ids == one-lane ids for C1/C2/C4/C8 at 1/2/3/8 lanes per pass\n");
}

void test_lanes_refuse() {
    const auto policy = strix::ernie::dspark_block_policy;
    LaneRig rig(2U, 2U);
    rig.commit(0U, 4U, 1U);
    rig.commit(1U, 6U, 1U);
    ernie_lanes::Scratch scratch;
    const std::vector<float> row{1.0F, 2.0F};
    std::array<std::uint32_t, 8> a{}, b{};
    const auto binding_for = [&](unsigned slot) -> LaneBinding& { return rig.bindings[slot]; };
    const auto refused = [&](std::vector<ernie_lanes::LaneRequest> requests) {
        try {
            ernie_lanes::forward_lanes(rig.device, policy, std::span<const ernie_lanes::LaneRequest>(requests),
                                       binding_for, scratch);
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    DS_CHECK(refused({{0U, 5U, 4U, row, std::span(a).first(3)}, {0U, 6U, 4U, row, std::span(b).first(3)}}),
             "one request per slot");
    DS_CHECK(refused({{0U, 5U, 3U, row, std::span(a).first(3)}}), "the anchor must be the committed frontier");
    DS_CHECK(refused({{1U, 5U, 6U, row, std::span(a).first(8)}}), "at most seven proposals");
    DS_CHECK(rig.device.run_lanes_calls == 0U && rig.device.appended == 0U, "a refused round runs nothing");
    DS_CHECK(!refused({{0U, 5U, 4U, row, std::span(a).first(0)}, {1U, 6U, 6U, row, std::span(b).first(0)}}) &&
                 rig.device.run_lanes_calls == 0U,
             "a round without proposals runs no pass");
}

// The device candidate chain (DsparkDevice::chain_lanes / markov_chain, STRIX_ERNIE_DSPARK_MARKOV_CAND): forward_lanes and
// the one-lane binding take an admitted lane's chain picks as its proposals and read a refused lane (or every lane when the
// chain does not run) row by row with select_lanes / select. A chain that reproduces the row readout leaves every lane's
// ids equal to the one-lane ids and runs no row readout; a refused lane alone is read row by row; a wrong chain changes the
// ids (negative control: the proposals really come from the chain).
struct ChainLaneDevice : LaneDevice {
    enum class Mode { agree, refuse_odd, off, wrong };
    ChainLaneDevice(unsigned slots, unsigned per_pass, Mode m) : LaneDevice(slots, per_pass), mode(m) {}
    Mode mode;
    std::uint64_t chain_calls = 0, chain_admitted = 0, chain_refused = 0;
    bool chain_lanes(std::span<const unsigned> which, std::span<const unsigned> rows, std::span<const unsigned> depth,
                     std::span<const std::uint32_t> anchors, std::span<std::uint32_t> out, std::span<std::uint8_t> admitted) {
        ++chain_calls;
        DS_CHECK(which.size() == depth.size() && which.size() == anchors.size() && which.size() == admitted.size(), "chain shape");
        if (mode == Mode::off) return false;
        std::size_t at = 0;
        for (std::size_t i = 0; i < which.size(); ++i) {
            DS_CHECK(depth[i] >= 1U && depth[i] <= rows.size(), "lane depth");
            if (mode == Mode::refuse_odd && which[i] % 2U == 1U) {
                admitted[i] = 0U;
                ++chain_refused;
            } else {
                std::uint32_t prev = anchors[i];
                for (unsigned j = 0; j < depth[i]; ++j) {
                    prev = pick(blocks.at(which[i]), rows[j], prev) + (mode == Mode::wrong && j == 1U ? 1U : 0U);
                    out[at + j] = prev;
                }
                admitted[i] = 1U;
                ++chain_admitted;
            }
            at += depth[i];
        }
        DS_CHECK(at == out.size(), "chain outputs");
        return true;
    }
    bool markov_chain(std::uint32_t anchor, std::span<const unsigned> rows, std::vector<std::uint32_t>& out) {
        const unsigned block = 0U, depth = static_cast<unsigned>(rows.size());
        std::uint8_t ok = 0U;
        out.assign(rows.size(), 0U);
        if (!chain_lanes(std::span(&block, 1U), rows, std::span(&depth, 1U), std::span(&anchor, 1U), std::span(out),
                         std::span(&ok, 1U)))
            return false;
        return ok != 0U;
    }
};

void test_chain_lanes() {
    using Mode = ChainLaneDevice::Mode;
    const auto policy = strix::ernie::dspark_block_policy;
    for (const Mode mode : {Mode::agree, Mode::refuse_odd, Mode::off, Mode::wrong}) {
        for (const unsigned lanes : {1U, 2U, 4U, 8U}) {
            for (const unsigned per_pass : {1U, 3U, 8U}) {
                LaneRig one(lanes, 1U);
                ChainLaneDevice dev(lanes, per_pass, mode);
                std::vector<ds::BlockForwardBinding<ChainLaneDevice>> bindings;
                bindings.reserve(lanes);
                for (unsigned s = 0; s < lanes; ++s) bindings.emplace_back(dev, policy, 127U);
                ernie_lanes::Scratch scratch;
                bool any_differs = false;
                for (unsigned round = 0; round < 4U; ++round) {
                    for (unsigned s = 0; s < lanes; ++s) {
                        const unsigned rows = round == 0U ? 5U + 3U * s : 1U + (s + round) % 4U;
                        one.commit(s, rows, round);
                        const auto first = bindings[s].committed_rows();
                        for (unsigned r = 0; r < rows; ++r) dev.taps[s][first + r] = mix(round * 977ULL + s * 131ULL + first + r);
                        bindings[s].committed(rows, first);
                    }
                    std::vector<std::vector<float>> anchor_rows(lanes, std::vector<float>(2U));
                    std::vector<std::vector<std::uint32_t>> want(lanes), got(lanes);
                    std::vector<ernie_lanes::LaneRequest> requests;
                    for (unsigned s = 0; s < lanes; ++s) {
                        const auto anchor = static_cast<std::uint32_t>(mix(round * 7ULL + s) % 50000U);
                        anchor_rows[s] = {float(anchor % 4096U), float((s + 1U) * (round + 3U))};
                        const unsigned k = 1U + (s * 3U + round) % 7U;
                        const auto position = one.bindings[s].committed_rows();
                        one.device.select_slot(s);
                        one.device.embedding = anchor_rows[s];
                        sp::ParallelBlockDrafter drafter(policy, one.bindings[s]);
                        drafter.start(anchor, position);
                        drafter.draft({}, k, want[s]);
                        got[s].assign(k, 0xffffffffU);
                        requests.push_back({s, anchor, position, anchor_rows[s], got[s]});
                    }
                    const auto selects_before = dev.select_calls;
                    ernie_lanes::forward_lanes(dev, policy, std::span<const ernie_lanes::LaneRequest>(requests),
                                               [&](unsigned slot) -> ds::BlockForwardBinding<ChainLaneDevice>& { return bindings[slot]; },
                                               scratch);
                    for (unsigned s = 0; s < lanes; ++s) {
                        if (mode == Mode::wrong) {
                            any_differs = any_differs || got[s] != want[s];
                            continue;
                        }
                        DS_CHECK(got[s] == want[s], "mode %d C%u per_pass %u round %u lane %u: chain ids differ from one-lane ids",
                                 static_cast<int>(mode), lanes, per_pass, round, s);
                    }
                    if (mode == Mode::agree)
                        DS_CHECK(dev.select_calls == selects_before, "an admitted pass runs no row readout");
                    if (mode == Mode::off) DS_CHECK(dev.select_calls > selects_before, "no chain: the row readout runs");
                    if (mode == Mode::refuse_odd && per_pass >= 2U && lanes >= 2U)
                        DS_CHECK(dev.select_calls > selects_before, "refused lanes are read row by row");
                }
                if (mode == Mode::wrong) DS_CHECK(any_differs, "negative control: a wrong chain must change the ids");
                if (mode == Mode::refuse_odd && per_pass >= 2U && lanes >= 2U)
                    DS_CHECK(dev.chain_refused > 0U && dev.chain_admitted > 0U, "both kinds of lane");
            }
        }
    }
    // the one-lane binding (BlockForwardBinding::forward): the chain gives the proposals, select is not called; refused or
    // off: the incumbent readout
    for (const Mode mode : {Mode::agree, Mode::off, Mode::refuse_odd}) {
        LaneRig one(1U, 1U);
        ChainLaneDevice dev(1U, 1U, mode);
        ds::BlockForwardBinding<ChainLaneDevice> binding(dev, policy, 127U);
        one.commit(0U, 9U, 5U);
        for (unsigned r = 0; r < 9U; ++r) dev.taps[0][r] = mix(5ULL * 977ULL + r);
        binding.committed(9U, 0U);
        const std::vector<float> row{3.0F, 4.0F};
        one.device.embedding = row;
        dev.embedding = row;
        std::vector<std::uint32_t> want, got;
        sp::ParallelBlockDrafter a(policy, one.bindings[0]), b(policy, binding);
        a.start(4242U, 9U);
        b.start(4242U, 9U);
        a.draft({}, 6U, want);
        b.draft({}, 6U, got);
        DS_CHECK(got == want, "one-lane chain mode %d", static_cast<int>(mode));
        DS_CHECK((dev.select_calls == 0U) == (mode != Mode::off), "one-lane select calls %llu in mode %d",
                 static_cast<unsigned long long>(dev.select_calls), static_cast<int>(mode));
    }
    std::printf("chain_lanes: admitted / refused / off lanes == one-lane ids; a wrong chain changes them\n");
}
}  // namespace

int main() {
    test_declaration();
    test_taps();
    test_readout_order();
    test_loop_equals_plain();
    test_lanes_equal_one_lane();
    test_lanes_refuse();
    test_chain_lanes();
    std::puts("ernie dspark tests OK");
    return 0;
}
