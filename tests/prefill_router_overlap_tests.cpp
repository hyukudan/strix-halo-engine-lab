// Router overlap of the tiled prompt schedule (strix/prefill_router_overlap.hpp): the admission, the proof that the
// router's and the shared expert's buffers are independent, and the ordering of the owner's stream against the one
// outstanding router. The serial schedule is the reference: every case that is not proven independent must join the
// router before the next step (zero route flips means the routed experts never start before the router's join).
#include "strix/prefill_router_overlap.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace ro = strix::prefill_router_overlap;
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
// Reference: every interval pair.
bool brute_disjoint(const ro::Comb& a, const ro::Comb& b) {
    for (std::uint64_t t = 0; t < a.count; ++t)
        for (std::uint64_t u = 0; u < b.count; ++u) {
            const std::uint64_t x = a.base + t * (a.count == 1U ? 0U : a.stride), y = b.base + u * (b.count == 1U ? 0U : b.stride);
            if (x < y + b.bytes && y < x + a.bytes) return false;
        }
    return true;
}
constexpr bool comb_static = ro::disjoint({4096U, 64U, 256U, 8U}, {4096U + 64U, 192U, 256U, 8U}) &&
    !ro::disjoint({4096U, 65U, 256U, 8U}, {4096U + 64U, 192U, 256U, 8U});
static_assert(comb_static);
static_assert(ro::admit({}) == ro::Decline::off);
}  // namespace

int main() {
    using ro::Action;
    using ro::Comb;
    using ro::Decline;

    // Validity.
    expect(!ro::valid({}) && !ro::valid({16U, 0U, 64U, 4U}) && !ro::valid({16U, 8U, 0U, 4U}), "empty, zero bytes or zero stride is invalid");
    expect(!ro::valid({16U, 65U, 64U, 4U}), "rows wider than their stride are invalid");
    expect(ro::valid({16U, 64U, 64U, 4U}) && ro::valid({16U, 1U << 20U, 0U, 1U}), "tight rows and one row are valid");
    expect(!ro::valid({UINT64_MAX - 64U, 32U, 64U, 4U}) && !ro::valid({UINT64_MAX - 8U, 16U, 0U, 1U}), "a family past the address space is invalid");
    expect(ro::end({100U, 8U, 64U, 4U}) == 100U + 3U * 64U + 8U && ro::end({100U, 8U, 999U, 1U}) == 108U, "end is one past the last row");
    expect(!ro::disjoint({}, {16U, 8U, 64U, 4U}) && !ro::disjoint({16U, 8U, 64U, 4U}, {}), "an invalid family is never proven disjoint");

    // The arena shape: every buffer of a step is one row view apart, so two buffers interleave row by row and their
    // hulls overlap although no byte is shared.
    const std::uint64_t view = 4096U, rows = 1458U;  // 11,664 prompt rows as 8-row tiles
    const Comb hidden{1U << 20U, 2048U, view, rows}, logits{(1U << 20U) + 2048U, 1024U, view, rows};
    const Comb indices{(1U << 20U) + 3072U, 40U, view, rows}, weights{(1U << 20U) + 3112U, 40U, view, rows};
    const Comb shared_out{(1U << 20U) + 3200U, 512U, view, rows}, shared_ws{(1U << 20U) + 3712U, 384U, view, rows};
    expect(ro::disjoint(hidden, logits) && ro::disjoint(logits, indices) && ro::disjoint(indices, weights) &&
        ro::disjoint(weights, shared_out) && ro::disjoint(shared_out, shared_ws) && ro::disjoint(shared_ws, hidden),
        "interleaved row buffers of one view are disjoint");
    expect(!ro::disjoint(logits, {(1U << 20U) + 3071U, 8U, view, rows}), "one shared byte per row is an overlap");
    expect(!ro::disjoint(shared_ws, {(1U << 20U) + view - 1U, 2U, view, rows}),
        "a buffer wrapping into the next row view overlaps that row's first buffer");
    // A different stride with meeting hulls is not proven (conservative), with separate hulls it is.
    expect(!ro::disjoint(hidden, {(1U << 20U) + 2048U, 16U, 2U * view, rows / 2U}), "different strides inside one hull are not proven disjoint");
    expect(ro::disjoint(hidden, {(1U << 20U) + rows * view, 16U, 2U * view, 4U}), "separate hulls are disjoint at any stride");
    // One contiguous buffer (an owner-held compact workspace) against a strided family.
    expect(ro::disjoint({(1U << 20U) + rows * view, 8U << 20U, 0U, 1U}, hidden), "a buffer after the arena rows is disjoint");
    expect(!ro::disjoint({(1U << 20U) + 2048U, 4096U, 0U, 1U}, hidden), "a buffer spanning a row view overlaps the family");
    expect(ro::disjoint({(1U << 20U) + 2048U, 1024U, 0U, 1U}, hidden) && !ro::disjoint({(1U << 20U) + 2048U, 1024U, 0U, 1U}, logits),
        "one buffer inside a row gap is disjoint from the neighbours and overlaps its own family");

    // disjoint() never claims more than the interval-pair reference, over every small phase, size and count.
    unsigned proven = 0, total = 0;
    for (std::uint64_t stride : {16U, 24U})
        for (std::uint64_t la = 1; la <= stride; la += 3U)
            for (std::uint64_t lb = 1; lb <= stride; lb += 2U)
                for (std::uint64_t off = 0; off < 3U * stride; ++off)
                    for (std::uint64_t na : {1U, 2U, 5U})
                        for (std::uint64_t nb : {1U, 3U, 5U})
                            for (std::uint64_t sb : {stride, stride + 8U}) {
                                const Comb a{1000U + 2U * stride, la, stride, na}, b{1000U + off, lb, sb, nb};
                                if (!ro::valid(a) || !ro::valid(b)) continue;
                                ++total;
                                const bool claim = ro::disjoint(a, b), truth = brute_disjoint(a, b);
                                if (claim) ++proven;
                                if (claim && !truth) { expect(false, "disjoint() claimed two overlapping families disjoint"); goto swept; }
                                if (claim != ro::disjoint(b, a)) { expect(false, "disjoint() is not symmetric"); goto swept; }
                            }
swept:
    expect(total > 10000U && proven > 1000U, "the sweep covered proven and unproven families");

    // tile_comb: three samples, one ascending stride.
    expect(ro::valid(ro::tile_comb(4096U, 4096U + 512U, 4096U + 9U * 512U, 64U, 10U)), "a strided buffer yields its family");
    expect(!ro::valid(ro::tile_comb(4096U, 4096U + 512U, 4096U + 8U * 512U, 64U, 10U)), "a last tile off the stride yields no family");
    expect(!ro::valid(ro::tile_comb(4096U, 4096U, 4096U, 64U, 10U)) && !ro::valid(ro::tile_comb(8192U, 4096U, 0U, 64U, 10U)),
        "equal or descending samples yield no family");
    expect(!ro::valid(ro::tile_comb(4096U, 4096U + 32U, 4096U + 9U * 32U, 64U, 10U)), "rows wider than the stride yield no family");
    expect(!ro::valid(ro::tile_comb(4096U, 4096U + 512U, 4096U, 64U, 1U)), "one tile yields no family");

    // Independence of the two steps.
    ro::StepExtents router, shared;
    expect(!ro::independent(router, shared), "steps without captured extents are not independent");
    router.reads = {hidden};
    router.writes = {logits, indices, weights};
    shared.reads = {hidden};
    shared.writes = {shared_out, shared_ws};
    expect(ro::independent(router, shared), "router and shared expert read one input and write their own buffers");
    {
        auto s = shared;  // the arena gave the shared workspace the bytes of the router's logits scratch
        s.writes[1] = logits;
        expect(!ro::independent(router, s), "a shared buffer on the router's scratch is a dependency");
        s = shared;  // the shared expert reads what the router writes (a gate slot in the route weights)
        s.reads.push_back(weights);
        expect(!ro::independent(router, s), "a shared read of a router output is a dependency");
        auto r = router;  // the router reads what the shared expert writes
        r.reads.push_back(shared_out);
        expect(!ro::independent(r, shared), "a router read of a shared output is a dependency");
        s = shared;
        s.writes.clear();
        expect(!ro::independent(router, s), "a step without writes was not captured");
        s = shared;
        s.writes.push_back({});
        expect(!ro::independent(router, s), "an invalid family is a dependency");
    }

    // Admission.
    const ro::RouterFacts on{true, false, false, false, false, 11664U};
    expect(ro::admit(on) == Decline::none, "an 11,664-row router step is admitted");
    {
        auto f = on; f.enabled = false; expect(ro::admit(f) == Decline::off, "the lever is off by default");
        f = on; f.observed = true; expect(ro::admit(f) == Decline::observed, "a step observer keeps the serial order");
        f = on; f.tap = true; expect(ro::admit(f) == Decline::tap, "the route tap keeps the serial order");
        f = on; f.handoff = true; expect(ro::admit(f) == Decline::gate, "a live router handoff keeps the serial order");
        f = on; f.touches_state = true; expect(ro::admit(f) == Decline::state, "persistent state keeps the serial order");
        f = on; f.rows = 8U; expect(ro::admit(f) == Decline::shape, "one tile keeps the serial order");
        f = on; f.rows = 20U; expect(ro::admit(f) == Decline::shape, "a partial tile keeps the serial order");
        f = on; f.rows = 16U; expect(ro::admit(f) == Decline::none, "two tiles are admitted");
    }
    // The step observer: only a step it reads. The MTP tap observer of the default route carries a predicate that
    // names the tap step alone, so a router step is not observed; a step dump (no predicate) reads every step.
    static_assert(!ro::step_observed(false, false, false) && !ro::step_observed(false, true, true));
    static_assert(ro::step_observed(true, false, false), "no predicate: every step is read");
    static_assert(!ro::step_observed(true, true, false), "a predicate that does not name the step");
    static_assert(ro::step_observed(true, true, true), "a predicate that names the step");
    {
        auto f = on; f.observed = ro::step_observed(true, true, false);
        expect(ro::admit(f) == Decline::none, "the MTP tap observer does not decline a router step");
        f.observed = ro::step_observed(true, false, false);
        expect(ro::admit(f) == Decline::observed, "an observer of every step declines");
    }
    // Handoff slots: absent (tiled prefill rows) or attached but empty (a fresh serial record) is not a dependency;
    // a published gate or validated-routes record is.
    {
        struct Gate { std::uintptr_t hidden = 0, gate = 0; const void* stream = nullptr; std::uint32_t route_step = 0; };
        struct Validation { std::uintptr_t indices = 0, weights = 0; const void* stream = nullptr; std::uint32_t layer = 0; };
        const Gate empty_gate{}, live_gate{0x1000U, 0x2000U, nullptr, 3U};
        const Validation empty_validation{}, live_validation{0x3000U, 0x4000U, nullptr, 7U};
        expect(!ro::live_handoff<Gate, Validation>(nullptr, nullptr), "no slots: no handoff");
        expect(!ro::live_handoff(&empty_gate, &empty_validation), "empty slots: no handoff");
        expect(ro::live_handoff(&live_gate, &empty_validation), "a published gate is a handoff");
        expect(ro::live_handoff(&empty_gate, &live_validation), "validated routes are a handoff");
        expect(ro::live_handoff<Gate, Validation>(nullptr, &live_validation) && ro::live_handoff<Gate, Validation>(&live_gate, nullptr),
            "either slot alone");
        auto f = on; f.handoff = ro::live_handoff(&empty_gate, &empty_validation);
        expect(ro::admit(f) == Decline::none, "attached empty slots are admitted");
    }
    static_assert(ro::kDeclines == static_cast<std::size_t>(Decline::shape) + 1U);
    expect(std::string_view(ro::name(Decline::gate)) == "handoff" && std::string_view(ro::name(Decline::none)) == "none",
        "declines are named");
    expect(std::string_view(ro::kEnvironment) == "STRIX_QPF2K_ROUTER_OVERLAP", "the lever's key");

    // Ordering. Layer steps: router, shared expert, routed experts, combine.
    {
        ro::Ledger l;
        expect(!l.pending() && l.before_step(3U, false, false) == Action::proceed && l.complete() == Action::proceed,
            "nothing outstanding: every step proceeds");
        l.fork(3U);
        expect(l.pending() && l.layer() == 3U, "the router of layer 3 is outstanding");
        expect(l.before_step(3U, true, true) == Action::proceed && l.pending(), "its independent shared expert runs beside it");
        expect(l.before_step(3U, false, false) == Action::join && !l.pending(), "the routed experts join the router first");
        expect(l.before_step(3U, false, false) == Action::proceed, "the combine follows without a second join");
        expect(l.forks() == 1U && l.overlapped() == 1U && l.serial_joins() == 0U, "one fork, one overlap");
    }
    {
        ro::Ledger l;  // a shared step that is not proven independent runs after the router
        l.fork(0U);
        expect(l.before_step(0U, true, false) == Action::join && !l.pending(), "a dependent shared expert joins the router first");
        expect(l.forks() == 1U && l.overlapped() == 0U && l.serial_joins() == 1U, "the fork fell back to the serial order");
    }
    {
        ro::Ledger l;  // another layer's shared step, a step without a layer, a second shared step
        l.fork(5U);
        expect(l.before_step(6U, true, true) == Action::join, "another layer's shared expert joins the router first");
        l.fork(5U);
        expect(l.before_step(std::nullopt, true, true) == Action::join, "a step without a layer joins the router first");
        l.fork(5U);
        expect(l.before_step(5U, true, true) == Action::proceed && l.before_step(5U, true, true) == Action::join,
            "only one shared-expert step runs beside a router");
        expect(l.serial_joins() == 2U && l.overlapped() == 1U, "joins without an overlap are counted");
    }
    {
        ro::Ledger l;  // the block ends (headless or coned) before the routed experts
        l.fork(39U);
        expect(l.before_step(39U, true, true) == Action::proceed && l.complete() == Action::join && !l.pending(),
            "the end of the block joins the router");
        expect(l.complete() == Action::proceed, "a second completion has nothing to join");
        l.fork(1U);
        bool threw = false;
        try { l.fork(2U); } catch (const std::logic_error&) { threw = true; }
        expect(threw, "a second router before the join is a schedule error");
        l.reset();
        expect(!l.pending(), "reset drops the outstanding router");
        threw = false;
        try { (void)l.layer(); } catch (const std::logic_error&) { threw = true; }
        expect(threw, "no layer without an outstanding router");
    }
    // Every step order of one layer: the routed experts never proceed while the router is outstanding.
    for (unsigned mask = 0; mask < 8U; ++mask) {
        ro::Ledger l;
        l.fork(7U);
        const bool has_shared = mask & 1U, indep = mask & 2U, other_first = mask & 4U;
        bool joined = false;
        if (other_first) joined = l.before_step(7U, false, false) == Action::join || joined;
        if (has_shared) joined = l.before_step(7U, true, indep) == Action::join || joined;
        joined = l.before_step(7U, false, false) == Action::join || joined;  // routed experts
        expect(joined && !l.pending(), "the router is joined before the routed experts in every order");
    }
    if (failures) return 1;
    std::puts("prefill router overlap tests: ok");
    return 0;
}
