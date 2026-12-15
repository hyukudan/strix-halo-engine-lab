// Loop adapter sidecar map (strix/core/loop_adapter.hpp): the Qwen3.8-27B gated_workspace layout is rebuilt from its
// rules (no third-party data in the tree) and must map to 682 tensors / 62,853,632 parameters, the counts of the
// published v3.1 header; broken variants must be refused naming the tensor; the LoRA host reference is checked.
// The host pack (per-pass folding, grouped -> tiled GDN value heads) is checked over a small synthetic sidecar.
#include "strix/core/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <limits>

namespace {
using strix::core::AdapterTensorInfo;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; }
}
void add(std::vector<AdapterTensorInfo>& v, std::string name, std::vector<std::uint64_t> shape) {
    std::uint64_t n = 4;
    for (const auto d : shape) n *= d;
    v.push_back({std::move(name), "F32", std::move(shape), 0, n});
}
// Qwen3.8-27B: H 5120, full attention on every 4th layer (layer % 4 == 3), GDN qkv 10240 / a,b 48 / out in 6144,
// attention q 12288 (gated) / k,v 1024 / o in 6144, MLP 17408. Core 24..39, coda 40..51, ranks 128/128/16, 7 rows.
std::vector<AdapterTensorInfo> qwen27_layout() {
    constexpr std::uint64_t H = 5120, R = 16, P = 7, Rm = 128, Re = 128, F = 17408;
    std::vector<AdapterTensorInfo> v;
    const auto e = std::string("workspace_entry.");
    add(v, e + "entry_a", {Re, 2 * H}); add(v, e + "entry_b", {H, Re});
    for (const char* g : {"g_mix", "g_state"}) {
        add(v, e + g + "_base", {H}); add(v, e + g + "_pass", {P, H}); add(v, e + g + "_rem", {P, H});
    }
    add(v, e + "norm_a.weight", {H}); add(v, e + "norm_s.weight", {H});
    const auto sites = [&](const std::string& p, unsigned layer, bool cond) {
        const auto lora = [&](const std::string& s, std::uint64_t in, std::uint64_t out) {
            add(v, p + s + ".lora_a", {R, in}); add(v, p + s + ".lora_b", {out, R});
            if (cond) { add(v, p + s + ".pass_delta", {P, R}); add(v, p + s + ".rem_delta", {P, R}); }
        };
        if (layer % 4 == 3) {
            lora("self_attn.q_proj", H, 12288); lora("self_attn.k_proj", H, 1024);
            lora("self_attn.v_proj", H, 1024); lora("self_attn.o_proj", 6144, H);
        } else {
            lora("linear_attn.in_proj_qkv", H, 10240); lora("linear_attn.in_proj_a", H, 48);
            lora("linear_attn.in_proj_b", H, 48); lora("linear_attn.out_proj", 6144, H);
        }
        lora("mlp.up_proj", H, F); lora("mlp.down_proj", F, H);
    };
    for (unsigned s = 0; s < 16; ++s) {
        const auto p = "core_steps." + std::to_string(s) + ".";
        sites(p + "layer.", 24 + s, true);
        add(v, p + "mixer.norm.weight", {H}); add(v, p + "mixer.gamma", {H}); add(v, p + "mixer.delta_kappa", {H});
        for (const char* g : {"gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"}) add(v, p + "mixer." + g, {P, H});
        add(v, p + "mixer.mix_a", {Rm, H}); add(v, p + "mixer.mix_b", {H, Rm});
    }
    for (unsigned c = 0; c < 12; ++c) sites("coda." + std::to_string(c) + ".", 40 + c, false);
    return v;
}
strix::core::LoopPlan plan(unsigned passes) {
    strix::core::LoopSpec s;
    s.declared = true; s.layers = 64; s.first = 24; s.last = 39; s.passes_native = 1; s.passes_max = 8;
    return s.plan(passes);
}
template <class Error = std::invalid_argument>
bool refuses(const std::function<void()>& f) {
    try { f(); } catch (const Error&) { return true; }
    return false;
}

void thinking_masks() {
    using strix::core::ThinkingRows;
    ThinkingRows cursor{7U, 8U};
    ThinkingRows{}.validate(9U);
    cursor.validate(9U);
    check(refuses([] { ThinkingRows{7U, 7U}.validate(9U); }), "equal thinking IDs refused");
    check(refuses([] { ThinkingRows{9U, 7U}.validate(9U); }), "opening ID at vocab refused");
    check(refuses([] { ThinkingRows{7U, 10U}.validate(9U); }), "closing ID past vocab refused");
    check(refuses([] { ThinkingRows{7U, ~0U}.validate(9U); }), "missing closing ID refused");
    check(refuses([] { ThinkingRows{~0U, 7U}.validate(9U); }), "missing opening ID refused");
    for (unsigned n : {1U, 16U, 63U, 64U, 65U}) {
        std::vector<std::uint32_t> ids(n, 2U);
        std::vector<std::uint8_t> flags(n);
        ids[0] = cursor.open;
        if (n > 1U) {
            ids[1] = cursor.close;
            ids[n - 1U] = cursor.open;
        }
        const bool after = cursor.mark(ids.data(), n, flags.data());
        check(after && !cursor.inside && flags.front() && flags.back(), "thinking preview includes opening and final rows");
        std::uint64_t mask = ~std::uint64_t{0};
        if (n <= ThinkingRows::mask_rows) {
            check(cursor.mark_mask(ids.data(), n, mask) == after && !cursor.inside, "mask previews without committing");
            check(mask == (1ULL | (1ULL << (n - 1U))), "mask first and last bits, high bits clear");
            for (unsigned r = 0; r < n; ++r)
                check(((mask >> r) & 1U) == flags[r], "mask matches byte flags");
        } else {
            check(refuses([&] { (void)cursor.mark_mask(ids.data(), n, mask); }), "65 rows cannot truncate to a mask");
            check(flags[1] == 0U && flags[63] == 0U && flags[64] == 1U, "wide flags keep row 64");
        }
        cursor.inside = after;
        const std::uint32_t close[] = {2, 8, 3};
        cursor.inside = cursor.mark_mask(close, 3, mask);
        check(!cursor.inside && mask == 1U, "next window continues thinking until the closing row");
    }
    std::uint64_t mask = 0;
    cursor.inside = cursor.mark_mask(&cursor.open, 1, mask);
    std::uint32_t wide[65]{};
    wide[64] = cursor.close;
    std::uint8_t flags[65]{};
    check(cursor.mark_mask(wide, 64, mask) && mask == ~std::uint64_t{0}, "all 64 rows active");
    cursor.inside = cursor.mark(wide, 65, flags);
    check(flags[0] && flags[63] && !flags[64] && !cursor.inside, "wide window closes inline thinking");
    // A speculative target may preview either delimiter and commit any prefix. Both
    // ranks must get the same next window as serial ingestion of just that prefix.
    for (unsigned i = 0; i < 64U; ++i) wide[i] = i % 5 == 0 ? 7U : i % 5 == 2 ? 8U : 0U;
    for (bool inside : {false, true}) {
        for (std::size_t keep = 0; keep <= 64U; ++keep) {
            ThinkingRows leader{7U, 8U, inside}, peer = leader, serial = leader;
            (void)leader.mark_mask(wide, 64U, mask);
            leader.commit_mask(mask, keep);
            std::uint64_t prefix = 0;
            (void)peer.mark_mask(wide, keep, prefix);
            peer.commit_mask(prefix, keep);
            serial.commit(wide, keep);
            check(leader.inside == serial.inside && peer.inside == serial.inside, "rejected think markers must not leak");
            const std::uint32_t next[] = {2, 7, 1, 8, 1};
            check(leader.commit(next, 5) == serial.commit(next, 5), "next window continues the accepted prefix");
        }
    }
    check(refuses([&] { cursor.commit_mask(mask, 65); }), "a thinking commit cannot shift past the mask");
    check(!ThinkingRows{}.mark_mask(wide, 64, mask) && mask == 0U, "disabled mask clears stale bits");
}

void state_admission() {
    using namespace strix::core;
    require_loop_start(false, 0, 0);
    auto depth = plan(4);
    require_fixed_loop_exit(depth);
    depth.exit_threshold = 0.5;
    check(depth.selective() && refuses([&] { require_fixed_loop_exit(depth); }), "selective fixed-depth plan refused");
    check(refuses<std::logic_error>([] { require_loop_start(true, 0, 0); }), "slots before adapter refused");
    check(refuses<std::logic_error>([] { require_loop_start(false, 1, 0); }), "single-pass prefix before adapter refused");
    check(refuses<std::logic_error>([] { require_loop_start(false, 0, 1); }), "pending window before adapter refused");
    for (const auto* op : {"configure_slots", "prefill_slot", "packed_slot_state_bytes", "state_bytes", "export_state", "import_state"}) {
        require_single_pass_state(false, op);
        check(refuses<std::logic_error>([&] { require_single_pass_state(true, op); }), op);
    }
}

void loop_accounting() {
    namespace bytes = strix::core::loop_bytes;
    constexpr std::size_t KiB = 1024, MiB = KiB * KiB, GiB = MiB * KiB;
    constexpr std::size_t matrix = 48U * 128U * 128U * sizeof(float), conv = 10240U * 4U * sizeof(std::uint16_t);
    constexpr std::size_t plane_row = 4U * 256U * sizeof(std::uint16_t);
    std::vector<bytes::Layer> layers;
    for (unsigned l = 0; l < 64; ++l)
        layers.push_back({(l + 1U) * MiB, l % 4U != 3U});  // unequal sizes expose repeating the wrong range
    constexpr std::size_t head = 513U * MiB;
    for (unsigned passes : {1U, 4U, 8U}) {
        const auto schedule = plan(passes);
        const std::size_t gdn = passes == 1U ? 48U : passes == 4U ? 84U : 132U;
        const std::size_t kv32 = passes == 1U ? 2 * GiB : passes == 4U ? 7 * GiB / 2 : 11 * GiB / 2;
        std::size_t weights = head;
        for (const auto v : schedule.schedule()) weights += layers[v.physical_layer].weights;
        for (unsigned context : {32768U, 131072U, 262144U}) {
            auto b = bytes::measure(schedule, layers, head, context, plane_row, matrix, conv);
            check(b.kv_plane == context * 2 * KiB && b.kv_per_position == kv32 / 32768U &&
                  b.kv_capacity == kv32 * (context / 32768U), "BF16 KV planes, row and capacity");
            for (std::size_t shadow : {2304U, 1280U}) {
                const auto mirrored = bytes::measure(schedule, layers, head, context, plane_row, matrix, conv, shadow);
                const auto visits = schedule.visits() - gdn;
                check(mirrored.kv_plane == b.kv_plane && mirrored.kv_per_position == b.kv_per_position + visits * shadow &&
                      mirrored.kv_capacity == b.kv_capacity + visits * shadow * context &&
                      mirrored.extra_state == b.extra_state + (passes - 1U) * 4U * shadow * context,
                      "per-visit shadow capacity preserves master plane size");
            }
            check(b.recurrent == gdn * (3 * MiB + 80 * KiB) && b.matrix_rw == gdn * 6 * MiB,
                  "GDN committed matrix + conv and matrix R+W traffic");
            const auto extra = 12 * (3 * MiB + 80 * KiB) + context * 16 * KiB;
            check(b.extra_per_pass == (passes == 1U ? 0U : extra) && b.extra_state == (passes - 1U) * extra,
                  "extra allocation per pass and total");
            check(b.visited_weights == weights, "trunk visits plus one head");
            if (passes > 1U) {
                b.adapter_weight(100, 1U);
                b.adapter_weight(200, passes - 1U);
                check(b.adapter_resident == 300 && b.visited_weights == weights + 100 + 200 * (passes - 1U),
                      "resident adapter vs once-only and repeated adapter weights");
            }
        }
    }
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    const auto overflow = [&](std::size_t capacity, std::size_t row, std::size_t state) {
        return refuses<std::overflow_error>([&] { (void)bytes::measure(plan(8), layers, head, capacity, row, state, conv); });
    };
    check(overflow(max / 2, plane_row, matrix), "KV plane overflow");
    check(overflow(max / (4 * plane_row), plane_row, matrix), "aggregate KV overflow");
    check(overflow(max / (44 * 2 * plane_row), plane_row, matrix), "combined KV and GDN overflow");
    check(overflow(1, 1U << 30, matrix), "KV row exceeds public counter");
    check(overflow(1, plane_row, max), "recurrent size overflow");
    check(overflow(1, plane_row, max / 160), "matrix read and write overflow");
    layers[24].weights = max / 4;
    check(overflow(1, plane_row, matrix), "visited weight product overflow");
    layers[24].weights = max / 8;
    check(overflow(1, plane_row, matrix), "visited weight sum overflow");
}
}  // namespace

int main() {
    using namespace strix::core;
    thinking_masks();
    state_admission();
    loop_accounting();
    const auto layout = qwen27_layout();
    check(layout.size() == 682, "layout has 682 tensors");
    const auto m = map_loop_adapter(layout, plan(4), 5120);
    check(m.parameters == 62853632ULL, "62,853,632 parameters");
    check(m.payload_bytes == 4ULL * 62853632ULL, "fp32 payload");
    check(m.entry_rank == 128 && m.mixer_rank == 128 && m.lora_rank == 16, "ranks from data");
    check(m.conditioning_rows == 7 && m.max_passes() == 8, "7 conditioning rows = 8 passes");
    check(m.anchor_layer == 23, "mixer anchor = layer 23");
    check(m.layers.size() == 28, "16 core + 12 coda layers");
    const auto* l27 = m.find(27);
    check(l27 && l27->core && l27->mixer && (l27->lora.count(AdapterSite::attn_q) != 0) &&
              !(l27->lora.count(AdapterSite::gdn_qkv) != 0), "layer 27 = attention core step with mixer");
    const auto* l40 = m.find(40);
    check(l40 && !l40->core && !l40->mixer && l40->lora.at(AdapterSite::gdn_qkv).out == 10240 &&
              !l40->lora.at(AdapterSite::gdn_qkv).pass_delta, "layer 40 = plain GDN coda LoRA");
    check(m.find(51) && m.find(51)->lora.count(AdapterSite::attn_o) != 0 && !m.find(52), "coda ends at 51");
    check(loop_adapter_semantics_known, "arithmetic documented");
    check(map_loop_adapter(layout, plan(8), 5120).max_passes() == 8, "8 passes accepted");

    check(refuses([&] { (void)map_loop_adapter(layout, plan(4), 4096); }), "wrong hidden refused");
    check(refuses([&] { auto v = layout; v.push_back({"lm_head.weight", "F32", {1}, 0, 4}); (void)map_loop_adapter(v, plan(4), 5120); }),
          "unknown tensor refused");
    check(refuses([&] { auto v = layout; v.push_back({"core_steps.16.mixer.gamma", "F32", {5120}, 0, 4}); (void)map_loop_adapter(v, plan(4), 5120); }),
          "core step past range refused");
    check(refuses([&] { auto v = layout; v.push_back({"coda.24.mlp.up_proj.lora_a", "F32", {16, 5120}, 0, 4}); (void)map_loop_adapter(v, plan(4), 5120); }),
          "coda past trunk refused");
    check(refuses([&] { auto v = layout; v.erase(std::remove_if(v.begin(), v.end(), [](const auto& t) { return t.name == "core_steps.5.mixer.mix_b"; }), v.end()); (void)map_loop_adapter(v, plan(4), 5120); }),
          "incomplete mixer refused");
    check(refuses([&] { auto v = layout; v.erase(std::remove_if(v.begin(), v.end(), [](const auto& t) { return t.name == "core_steps.0.layer.mlp.up_proj.rem_delta"; }), v.end()); (void)map_loop_adapter(v, plan(4), 5120); }),
          "missing conditioning refused");
    check(refuses([&] { auto v = layout; for (auto& t : v) if (t.name == "coda.0.mlp.up_proj.lora_a") t.shape = {8, 5120}; (void)map_loop_adapter(v, plan(4), 5120); }),
          "rank mismatch refused");
    check(refuses([&] { auto v = layout; v[0].dtype = "I8"; (void)map_loop_adapter(v, plan(4), 5120); }), "dtype refused");

    // LoRA reference: x = [1,2], A = [[1,0],[0,1],[1,1]] (rank 3), B = [[1,1,1]], scale 2 -> y += 2 * (1+2+3) = 12.
    {
        const float x[] = {1.F, 2.F}, a[] = {1.F, 0.F, 0.F, 1.F, 1.F, 1.F}, b[] = {1.F, 1.F, 1.F};
        float y[] = {0.5F}, scratch[3];
        lora_row_reference(x, a, b, 3, 2.F, y, scratch);
        check(y[0] == 12.5F, "lora_row_reference");
    }

    // Slots: T = 4 -> (0,2) (1,1) (2,0); trained depth 4 caps slots at 2 (T = 8 pass 7 -> (2,0), pass 1 -> (0,2)).
    {
        const auto s1 = adapter_slots(1, 4, 7, 4), s2 = adapter_slots(2, 4, 7, 4), s3 = adapter_slots(3, 4, 7, 4);
        check(s1.pass == 0 && s1.remaining == 2 && s2.pass == 1 && s2.remaining == 1 && s3.pass == 2 && s3.remaining == 0,
              "slots T=4");
        const auto s7 = adapter_slots(7, 8, 7, 4), s8 = adapter_slots(1, 8, 7, 4);
        check(s7.pass == 2 && s7.remaining == 0 && s8.pass == 0 && s8.remaining == 2, "slots capped by trained depth");
        check(refuses([] { (void)adapter_slots(0, 4, 7, 4); }), "pass 0 has no slots");
    }
    // Zero gates: entry = anchor, mixer = identity; full state gate: entry = state rescaled to the anchor RMS.
    {
        constexpr std::size_t h = 4, r = 2;
        const std::vector<float> a{1.F, -2.F, 3.F, 0.5F}, st{4.F, 1.F, -1.F, 2.F}, ones(h, 1.F), zeros(h, 0.F),
            ea(r * 2 * h, 0.25F), eb(h * r, 0.5F), ma(r * h, 0.3F), kappa(h, 0.5F);
        std::vector<float> x(h), scratch(3 * h + r);
        entry_row_reference(a, st, {ones, ones, ea, eb, zeros, zeros}, x, scratch);
        check(x == a, "entry with zero gates = anchor");
        entry_row_reference(a, st, {ones, ones, ea, eb, ones, zeros}, x, scratch);
        check(std::fabs(mean_square(x) - mean_square(a)) < 1e-4F && x[0] > 0.F && x[2] < 0.F,
              "entry with gate 1 = state at the anchor RMS");
        std::vector<float> y = a, ms(2 * h + r);
        mixer_row_reference(y, st, {ones, ma, eb, zeros, zeros}, ms);
        check(y == a, "mixer with zero gates = identity");
        mixer_row_reference(y, st, {ones, ma, eb, zeros, kappa}, ms);
        check(y[1] == -3.F, "mixer kappa scales x");
        std::vector<float> o(h);
        loopcd_row_reference(a, st, 0.F, true, o);
        check(o == a, "loopcd omega 0 = identity");
        loopcd_row_reference(a, st, 0.15F, false, o);
        check(o == a, "loopcd off on non-thinking rows");
        loopcd_row_reference(a, st, 0.15F, true, o);
        check(std::fabs(mean_square(o) - mean_square(a)) < 1e-4F && o != a, "loopcd keeps the RMS");
        std::vector<float> sc(r);
        const std::vector<float> pd{0.F, 0.F, 1.F, 1.F}, rd{0.5F, 0.5F, 0.F, 0.F};
        lora_rank_scale(32.F, pd, rd, {1, 0}, sc);
        check(sc[0] == 40.F && sc[1] == 40.F, "core LoRA scale = alpha/r (1 + pd + rd)");
        lora_rank_scale(32.F, {}, {}, {}, sc);
        check(sc[0] == 16.F, "coda LoRA scale = alpha/r");
    }

    {  // GDN value heads: tiled position t holds grouped head g; both read the same key head.
        using strix::core::grouped_value_head;
        std::vector<bool> seen(48, false);
        bool same_key = true;
        for (unsigned t = 0; t < 48; ++t) {
            const unsigned g = grouped_value_head(t, 16, 48);
            if (g < 48) seen[g] = true;
            same_key = same_key && g / 3U == t % 16U;
        }
        check(same_key && std::all_of(seen.begin(), seen.end(), [](bool b) { return b; }), "tiled <- grouped permutation");
        check(grouped_value_head(1, 2, 4) == 2 && grouped_value_head(2, 2, 4) == 1, "tiled 1 <- grouped 2 (2 key heads)");
    }
    {  // Host pack over a synthetic sidecar: H 32, core layers 1..2 (GDN, attention), coda layer 3, 3 rows (4 passes).
        using namespace strix::core;
        const std::uint64_t H = 32, P = 3, Re = 4, Rm = 4, R = 2, I = 48, GC = 32, GV = 16, VH = 4, QW = 48, KW = 8;
        std::vector<AdapterTensorInfo> v;
        const auto put = [&](std::string name, std::vector<std::uint64_t> shape) { add(v, std::move(name), std::move(shape)); };
        for (const char* n : {"norm_a.weight", "norm_s.weight", "g_mix_base", "g_state_base"}) put(std::string("workspace_entry.") + n, {H});
        for (const char* n : {"g_mix_pass", "g_mix_rem", "g_state_pass", "g_state_rem"}) put(std::string("workspace_entry.") + n, {P, H});
        put("workspace_entry.entry_a", {Re, 2 * H});
        put("workspace_entry.entry_b", {H, Re});
        const auto lora = [&](const std::string& site, std::uint64_t in, std::uint64_t out, bool conditioned) {
            put(site + ".lora_a", {R, in});
            put(site + ".lora_b", {out, R});
            if (conditioned) { put(site + ".pass_delta", {P, R}); put(site + ".rem_delta", {P, R}); }
        };
        for (unsigned s = 0; s < 2; ++s) {
            const std::string mx = "core_steps." + std::to_string(s) + ".mixer.";
            for (const char* n : {"norm.weight", "gamma", "delta_kappa"}) put(mx + n, {H});
            for (const char* n : {"gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"}) put(mx + n, {P, H});
            put(mx + "mix_a", {Rm, H});
            put(mx + "mix_b", {H, Rm});
            const std::string l = "core_steps." + std::to_string(s) + ".layer.";
            if (s == 0) {
                lora(l + "linear_attn.in_proj_qkv", H, GC, true);
                lora(l + "linear_attn.in_proj_a", H, VH, true);
                lora(l + "linear_attn.out_proj", GV, H, true);
            } else {
                lora(l + "self_attn.q_proj", H, QW, true);
                lora(l + "self_attn.k_proj", H, KW, true);
            }
            lora(l + "mlp.up_proj", H, I, true);
            lora(l + "mlp.down_proj", I, H, true);
        }
        lora("coda.0.linear_attn.in_proj_qkv", H, GC, false);
        std::uint64_t off = 0;
        for (auto& t : v) { t.offset = off; off += t.bytes; }
        std::vector<std::byte> file(static_cast<std::size_t>(off));
        for (std::size_t i = 0; i < file.size() / 4; ++i) {
            const float f = 0.5F * std::sin(0.37F * static_cast<float>(i)) + 0.01F * static_cast<float>(i % 7U);
            std::memcpy(file.data() + 4 * i, &f, 4);
        }
        const auto at = [&](const std::string& name) {
            for (const auto& t : v)
                if (t.name == name) return decode_adapter_tensor(t, file.data());
            return std::vector<float>{};
        };
        LoopPlan pl{4, 1, 3, 3};
        const auto sm = map_loop_adapter(v, pl, static_cast<unsigned>(H));
        const ValueHeadOrder order{2, 4, 4, 4, true};
        LoopAdapterDepth depth;
        depth.passes = 3; depth.trained_passes = 3; depth.omega_min_passes = 3; depth.lora_alpha = 4.F; depth.omega = 0.15F;
        const auto pk = build_loop_adapter_pack(sm, file.data(), depth, order);
        check(pk.entry.size() == 2 && pk.omega == 0.15F && pk.layers.size() == 3, "pack: 2 later passes, omega at 3 passes");
        {
            const auto base = at("workspace_entry.g_state_base"), pass = at("workspace_entry.g_state_pass"),
                       rem = at("workspace_entry.g_state_rem"), mix = at("workspace_entry.g_mix_base");
            const auto s1 = adapter_slots(1, 3, 3, 3);
            bool ok = true;
            for (std::size_t i = 0; i < H; ++i)
                ok = ok && pk.entry[0].gate_state[i] == std::tanh(base[i] + pass[s1.pass * H + i] + rem[s1.remaining * H + i]);
            check(ok && pk.entry[1].gate_mix[0] != mix[0], "pack: tanh-folded entry gate of pass 1");
            const auto a = at("workspace_entry.entry_a");
            check(pk.entry_a_state.w[H] == a[2 * H] && pk.entry_a_anchor.w[H + 3] == a[3 * H + 3], "pack: entry_a halves [ns ; na]");
        }
        {
            const auto* l1 = pk.find(1);
            const auto* qkv = l1 ? l1->find(AdapterSite::gdn_qkv) : nullptr;
            const auto b = at("core_steps.0.layer.linear_attn.in_proj_qkv.lora_b");
            const auto pd = at("core_steps.0.layer.linear_attn.in_proj_qkv.pass_delta");
            const auto rd = at("core_steps.0.layer.linear_attn.in_proj_qkv.rem_delta");
            std::vector<float> sc(R);
            lora_rank_scale(4.F, pd, rd, adapter_slots(2, 3, 3, 3), sc);
            // Q/K rows (16) keep their place; V block t (4 rows) is grouped block g(t): tiled 1 <- grouped 2.
            const bool qk = qkv && qkv->b.size() == 2 && qkv->b[1].w[5 * R + 1] == b[5 * R + 1] * sc[1];
            const bool vrow = qkv && qkv->b[1].w[(16 + 4 * 1) * R + 0] == b[(16 + 4 * 2) * R + 0] * sc[0];
            check(qk && vrow, "pack: core LoRA B x pass scale, qkv V rows tiled");
            const auto* ga = l1 ? l1->find(AdapterSite::gdn_a) : nullptr;
            const auto ba = at("core_steps.0.layer.linear_attn.in_proj_a.lora_b");
            const auto pda = at("core_steps.0.layer.linear_attn.in_proj_a.pass_delta");
            const auto rda = at("core_steps.0.layer.linear_attn.in_proj_a.rem_delta");
            lora_rank_scale(4.F, pda, rda, adapter_slots(1, 3, 3, 3), sc);
            check(ga && ga->b[0].w[1 * R] == ba[2 * R] * sc[0] && ga->b[0].w[2 * R] == ba[1 * R] * sc[0],
                  "pack: a rows tiled per value head");
            const auto* go = l1 ? l1->find(AdapterSite::gdn_out) : nullptr;
            const auto ao = at("core_steps.0.layer.linear_attn.out_proj.lora_a");
            check(go && go->a.w[GV + 4 * 1 + 2] == ao[GV + 4 * 2 + 2], "pack: out_proj lora_a columns tiled");
            check(l1 && l1->mixer.size() == 2 && l1->mix_a.rows == Rm, "pack: mixer per later pass");
        }
        {
            const auto* l3 = pk.find(3);
            const auto* q = l3 ? l3->find(AdapterSite::gdn_qkv) : nullptr;
            const auto b = at("coda.0.linear_attn.in_proj_qkv.lora_b");
            check(q && !l3->core && q->b.size() == 1 && q->b[0].w[1] == b[1] * 2.F, "pack: coda LoRA B x alpha/r");
        }
        depth.passes = 2;
        check(build_loop_adapter_pack(sm, file.data(), depth, order).omega == 0.F, "pack: no extrapolation below omega_min_passes");
        depth.lora_alpha = 0.F;
        check(refuses([&] { (void)build_loop_adapter_pack(sm, file.data(), depth, order); }), "pack: LoRA without alpha refused");
    }
    {  // Thinking rows: the opening row and the rows after it, not the closing row; the state carries across windows.
        strix::core::ThinkingRows th;
        th.open = 7; th.close = 8;
        const std::uint32_t w1[] = {1, 7, 2, 3}, w2[] = {4, 8, 5};
        std::uint8_t f1[4], f2[3];
        th.inside = th.mark(w1, 4, f1);
        th.inside = th.mark(w2, 3, f2);
        check(f1[0] == 0 && f1[1] == 1 && f1[3] == 1 && f2[0] == 1 && f2[1] == 0 && f2[2] == 0 && !th.inside, "thinking rows");
        strix::core::ThinkingRows none;
        check(!none.mark(w1, 4, f1) && f1[1] == 0, "no think ids: no thinking rows");
    }

    if (failures == 0) std::puts("strix-loop-adapter-tests PASS");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
