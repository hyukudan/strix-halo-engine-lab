// Host check of moe_core/exl3_rot_residency.hpp CodesResidency: the codes-scratch reuse rule of exl3_rot::Pass::encode.
// A model of the one scratch (its content = the serial of the layer whose codes it holds, per stream order) runs the call
// sequences an engine issues: a layer-major prefill group (the chunks of one layer back to back), chunk-major order, a
// nested child task between two parent chunks, a stream change, a rebuilt layer, a failed encode. Every pass must read
// its own layer's codes; the number of encodes must be one per (layer, run of the same stream). Negative controls: rules
// that ignore the stream, ignore the layer, or keep the key after a failed encode are caught by the same checker.
#include "moe_core/exl3_rot_residency.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace er = strix::moe_core::exl3_rot;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

struct Call {
    std::uint64_t layer;  // Layer serial
    int stream;           // stream id (models hipStream_t identity)
    bool fail = false;    // the encode enqueue fails (the pass then aborts)
};

// The rule under test, or a deliberately broken one (negative controls).
enum class Rule { shipped, ignore_stream, ignore_layer, keep_after_failure };

struct Model {
    er::CodesResidency held{};
    std::uint64_t scratch = 0;  // whose codes are in the scratch (0 = garbage)
    int scratch_stream = -1;    // the stream that wrote them
    unsigned encodes = 0, wrong_reads = 0, unordered_reads = 0;
    Rule rule = Rule::shipped;
    std::vector<int> streams{0, 1, 2};
    const void* sp(int s) const { return &streams[static_cast<std::size_t>(s)]; }
    bool holds(const Call& c) const {
        switch (rule) {
        case Rule::ignore_stream: return held.layer != 0U && held.layer == c.layer;
        case Rule::ignore_layer: return held.layer != 0U && held.stream == sp(c.stream);
        default: return held.holds(c.layer, sp(c.stream));
        }
    }
    void pass(const Call& c) {  // Pass::encode then the routed read
        if (!holds(c)) {
            if (rule != Rule::keep_after_failure) held.clear();
            if (c.fail) {
                scratch = 0;  // a failed enqueue may have written part of the scratch
                return;       // the pass aborts: no read
            }
            scratch = c.layer;
            scratch_stream = c.stream;
            ++encodes;
            held.hold(c.layer, sp(c.stream));
        }
        if (scratch != c.layer) ++wrong_reads;
        if (scratch_stream != c.stream) ++unordered_reads;  // reads codes another stream wrote: no ordering
    }
};

Model run(const std::vector<Call>& calls, Rule rule = Rule::shipped) {
    Model m;
    m.rule = rule;
    for (const auto& c : calls) m.pass(c);
    return m;
}

std::vector<Call> layer_major(unsigned layers, unsigned chunks, std::uint64_t first, int stream = 0) {
    std::vector<Call> v;
    for (unsigned l = 0; l < layers; ++l)
        for (unsigned c = 0; c < chunks; ++c) v.push_back({first + l, stream});
    return v;
}
}  // namespace

int main() {
    {   // Key rule itself.
        er::CodesResidency r;
        int a = 0, b = 0;
        check(!r.holds(0U, nullptr) && !r.holds(1U, &a), "empty residency holds nothing (serial 0 is never held)");
        r.hold(5U, &a);
        check(r.holds(5U, &a) && !r.holds(5U, &b) && !r.holds(6U, &a) && !r.holds(0U, &a), "holds only (layer, stream)");
        r.hold(0U, &a);
        check(!r.holds(0U, &a), "an unbuilt layer (serial 0) is never reused");
        r.hold(7U, nullptr);
        check(r.holds(7U, nullptr) && !r.holds(7U, &a), "the null (default) stream is a stream like any other");
        r.clear();
        check(!r.holds(7U, nullptr), "clear drops the key");
        const std::uint64_t s1 = er::next_layer_serial(), s2 = er::next_layer_serial();
        check(s1 != 0U && s2 != 0U && s1 != s2, "layer serials are nonzero and distinct");
    }
    {   // MiniMax 8K: one group of 2 chunks, 55 A4 layers; routed bank. Before: 110 encodes; now 55.
        for (unsigned chunks : {1U, 2U, 4U, 8U}) {
            const auto m = run(layer_major(55, chunks, 100));
            check(m.wrong_reads == 0 && m.unordered_reads == 0, "layer-major group reads its own layer's codes");
            check(m.encodes == 55U, "one encode per layer for a group of " + std::to_string(chunks) + " chunks");
        }
    }
    {   // Chunk-major (no group): every pass is a new layer -> encodes every time, still correct.
        std::vector<Call> v;
        for (unsigned c = 0; c < 2; ++c)
            for (unsigned l = 0; l < 5; ++l) v.push_back({200U + l, 0});
        const auto m = run(v);
        check(m.wrong_reads == 0 && m.encodes == 10U, "chunk-major order encodes every pass");
    }
    {   // A nested child task (its own layer) between two parent chunks of layer L: the parent re-encodes.
        const std::vector<Call> v{{300, 0}, {301, 0}, {300, 0}, {300, 0}};
        const auto m = run(v);
        check(m.wrong_reads == 0 && m.encodes == 3U, "a child task between parent chunks forces a re-encode");
    }
    {   // Same layer on another stream: re-encode on that stream (no cross-stream read).
        const std::vector<Call> v{{400, 0}, {400, 1}, {400, 1}, {400, 0}};
        const auto m = run(v);
        check(m.wrong_reads == 0 && m.unordered_reads == 0 && m.encodes == 3U, "a stream change re-encodes");
    }
    {   // A failed encode leaves nothing held: the retry encodes again.
        const std::vector<Call> v{{500, 0}, {501, 0, true}, {500, 0}, {500, 0}};
        const auto m = run(v);
        check(m.wrong_reads == 0 && m.encodes == 2U, "a failed encode is never reused");
    }
    {   // A rebuilt layer (release + build_layer) takes a new serial even if the engine reuses the same slot.
        const std::uint64_t a = er::next_layer_serial(), b = er::next_layer_serial();
        const auto m = run({{a, 0}, {b, 0}});
        check(m.wrong_reads == 0 && m.encodes == 2U && a != b, "a rebuilt layer is a new key");
    }
    // Negative controls: each broken rule must be caught by the checker above on one of these sequences.
    {
        const std::vector<Call> streams{{600, 0}, {600, 1}};
        check(run(streams, Rule::ignore_stream).unordered_reads != 0, "negative control: ignoring the stream is caught");
        const std::vector<Call> layers{{700, 0}, {701, 0}};
        check(run(layers, Rule::ignore_layer).wrong_reads != 0, "negative control: ignoring the layer is caught");
        // A failed encode of another layer clobbers part of the scratch; a rule that keeps the old key reuses garbage.
        const std::vector<Call> fail{{800, 0}, {801, 0, true}, {800, 0}};
        check(run(fail).wrong_reads == 0, "the shipped rule re-encodes after a failed encode");
        check(run(fail, Rule::keep_after_failure).wrong_reads != 0, "negative control: keeping the key after a failed encode is caught");
    }
    std::printf(failures == 0 ? "exl3_rot codes residency host tests: PASS\n" : "exl3_rot codes residency host tests: FAIL\n");
    return failures == 0 ? 0 : 1;
}
