#include "strix/attn/gdp_linear_attention.hpp"
#include "strix/attn/selected_mqa_reference.hpp"
#include "strix/exec/gpu_rows.cuh"
#ifndef __HIPCC__
#include "strix/exec/gpu_rows_screen.cuh"
#endif
#include "strix/moe/planar_experts.hpp"
#include "strix/spec/draft_budget.hpp"
#include <iostream>
#include <random>
#ifdef STRIX_ROW_TIERSTREAM
#include "nemochonk/tiers.hpp"
#endif
#ifdef STRIX_ROW_EP2
#include "strix/dist/open_transport.hpp"
#include "strix/exec/ep_rows.hpp"
#endif
using namespace strix;
using namespace strix::exec::gpu_rows;
Vec sample(unsigned n) {
    static std::mt19937 gen(37);
    Vec v(n);
    for (auto &x : v)
        x = float(int(gen() % 257) - 128) / 128;
    return v;
}
void compare(Row a, Row b) {
    if (a.size() != b.size())
        throw std::runtime_error("size");
    float err = 0;
    for (unsigned i = 0; i < a.size(); i++) {
        if (!std::isfinite(a[i] - b[i]))
            throw std::runtime_error("nonfinite");
        err = std::max(err, std::abs(a[i] - b[i]));
    }
    std::cout << "max_abs " << err << std::endl;
    if (err >= 1e-4f)
        throw std::runtime_error("error");
}
void gdp_test() {
    attn::gdp::State cpu({40, 128, 64, 4, 3, -20, 1e-5f, true});
    Recurrent<128, 64, 3, 4> gpu(40);
    auto taps = sample(40 * 704 * 4), a = sample(40), b = sample(40), gain = sample(2560);
    for (int t = 0; t < 8; t++) {
        auto x = sample(40 * 704), beta = sample(120), decay = sample(40), gate = sample(2560);
        compare(cpu.step(x, taps, beta, decay, a, b, gate, gain),
                gpu.step(x, taps, beta, decay, a, b, gate, gain));
        compare(cpu.recurrent(), gpu.memory.get());
    }
}
Vec round_cache(Vec x) {
    for (float &v : x)
        v = sf::e4m3(sf::e4m3_encode(v));
    return x;
}
void dsa_test() {
    Cache scaled(1, 256, 0, 1);
    Ids first{0};
    Vec extremes(256, 1024.f);
    std::fill_n(extremes.begin(), 128, 0.0001220703125f);
    compare(scaled.step(Vec(256), Vec(256), extremes, {}, {}, {}, first), extremes);
    attn::MqaHistory cpu;
    Cache cache(1048576, 256, 128, 3), reuse(131072, 256, 0, 3);
    Ids ids;
    for (int t = 0; t < 9; t++) {
        auto q = sample(8192), k = sample(256), v = sample(256), key = sample(128), iq = sample(1024),
             w = sample(8);
        auto ref = cpu.step({32, 1, 256, 8, 128, 3, true, true, true}, q,
                            {round_cache(k), round_cache(v), round_cache(key)}, iq, w);
        compare(ref, cache.step(q, k, v, key, iq, w, ids));
        compare(ref, reuse.step(q, k, v, {}, {}, {}, ids));
    }
}
void boundary_test() {
    // Exercise the final absolute address, a tied prefix and the 2048-row cutoff.
    Cache cache(1048576, 256, 128, 2048);
    cache.kv.zero();
    cache.index.zero();
    cache.kv_scales.zero();
    cache.index_scales.zero();
    cache.used = cache.capacity - 1;
    Ids ids;
    Vec q(8192), k(256), v(256, 2.f), key(128, 1.f), iq(1024, 1.f), weights(8, 1.f);
    auto result = cache.step(q, k, v, key, iq, weights, ids);
    if (ids.front() != cache.capacity - 1 || ids.back() != 2046)
        throw std::runtime_error("long prefix ordering");
    compare(result, Vec(q.size(), 2.f / 2048));
    try {
        cache.step(q, k, v, key, iq, weights, ids);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("prefix overflow");
}
void moe_test() {
    // Bias ranks the second expert first, but its unbiased mass is smaller.
    Buffer<> scores(Vec{0.f, -std::log(3.f), 2.f}), offsets(Vec{0.f, 2.f, -4.f}), mass(2);
    Buffer<unsigned> ids(2);
    route<<<1, 1>>>(scores.p, offsets.p, 3, 2, ids.p, mass.p);
    if (ids.get() != Ids{1, 0})
        throw std::runtime_error("biased ranking");
    compare(mass.get(), Vec{1.f / 3, 2.f / 3});
    constexpr unsigned L = 1536, H = 7168, N = L * H / 32;
    std::vector<Byte> planar(N * 34), b17(N * 34);
    for (unsigned m = 0; m < 2; m++) {
        auto p = planar.data() + m * N * 17;
        for (unsigned i = 0; i < N; i++) {
            auto b = b17.data() + (m * N + i) * 17;
            b[0] = p[N * 16 + i] = 116 + i % 3;
            for (unsigned j = 0; j < 16; j++)
                p[i * 16 + j] = Byte((i * 37 + j * 19) % 256);
            for (unsigned j = 0; j < 16; j++) {
                auto a = p[i * 16 + j / 2], c = p[i * 16 + 8 + j / 2];
                b[j + 1] = ((a >> (4 * (j % 2))) & 15) | ((c >> (4 * (j % 2))) << 4);
            }
        }
    }
    moe::latent::Contract c{5632, L, H, 1, 1, 3.16f, 1e-5f, 16};
    auto e = moe::latent::planar_experts(c, planar)[0];
    auto z = sample(L);
    auto h = e.w1.apply(z, H);
    for (auto &a : h) {
        a = 16 * std::tanh(std::max(a, 0.f) / 16);
        a *= a;
    }
    auto ref = e.w2.apply(h, L);
    for (auto &a : ref)
        a *= c.scale;
    Vec logits(512), bias(512);
    for (unsigned i = 0; i < 512; i++)
        bias[i] = float(i) / 512;
    for (auto layout : {Layout::planar, Layout::b17}) {
        unsigned next = 512;
        auto y =
            mixture(logits, bias, 10, c.scale, z, H, 16, layout, [&](unsigned id) -> std::span<const Byte> {
                if (id != --next)
                    throw std::runtime_error("route");
                return layout == Layout::planar ? planar : b17;
            });
        compare(ref, y);
    }
}
void mtp_test() {
    // Compare the scheduler to target-only decoding across round boundaries.
    for (unsigned wrong = 0; wrong <= 3; wrong++) {
        unsigned committed = 0, cursor = 0;
        auto y = greedy(
            {1.f}, 12, 11, 3,
            [&](unsigned id) {
                if (id != ++committed)
                    throw std::runtime_error("target rollback");
                return Vec{float(id + 1)};
            },
            [&](const Vec &, unsigned id) {
                if (++cursor != id && id < 20)
                    throw std::runtime_error("cache rollback");
                return Vec{float(id + 1 + ((id % 4 == wrong && wrong != 0) ? 20 : 0))};
            },
            [](Row x) { return unsigned(x[0]); }, cursor);
        if (y != Ids{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11} || cursor != committed)
            throw std::runtime_error("greedy verification");
    }
    auto fusion = sample(32 * 64), head = sample(64 * 32);
    Vec hidden = sample(32), cpu = hidden;
    Ids draft, target;
    for (int t = 0; t < 3; t++) {
        auto e = sample(32);
        hidden.insert(hidden.end(), e.begin(), e.end());
        cpu.insert(cpu.end(), e.begin(), e.end());
        hidden = project(fusion, hidden, 32);
        cpu = moe::latent::project(fusion, cpu, 32);
        auto a = project(head, hidden, 64), b = moe::latent::project(head, cpu, 64);
        draft.push_back(std::max_element(a.begin(), a.end()) - a.begin());
        target.push_back(std::max_element(b.begin(), b.end()) - b.begin());
    }
    target.push_back(73);
    for (unsigned i = 0; i <= 3; i++) {
        auto v = target;
        v[i] = 73;
        auto s = verify(draft, v, 99);
        if (s.accepted != i || s.bonus != 73)
            throw std::runtime_error("accept");
    }
    if (verify(draft, target, draft[0]).accepted)
        throw std::runtime_error("stop");
}
// Rows of one routed layer with overlapping routes.
struct RouteRows {
    std::vector<Vec> logits, z;
    std::vector<Routing> routes;
    Vec bias;
};
RouteRows route_rows(const std::vector<Ids> &ids, unsigned experts, unsigned width) {
    RouteRows rows;
    rows.bias.assign(experts, 0.f);
    for (auto &row : ids) {
        Vec logits(experts, -4.f);
        for (size_t j = 0; j < row.size(); ++j)
            logits[row[j]] = 2.f + float(j) / 8;
        rows.routes.push_back(routes(logits, rows.bias, unsigned(row.size())));
        // The router ranks by descending logit.
        if (rows.routes.back().ids != Ids(row.rbegin(), row.rend()))
            throw std::runtime_error("route order");
        rows.logits.push_back(logits);
        rows.z.push_back(sample(width));
    }
    return rows;
}
void sweep_test() {
    constexpr unsigned L = 64, H = 128, experts = 8, N = L * H / 32;
    std::vector<std::vector<Byte>> bank(experts, std::vector<Byte>(N * 34));
    std::mt19937 gen(5);
    for (auto &unit : bank)
        for (unsigned m = 0; m < 2; m++) {
            auto p = unit.data() + m * N * 17;
            for (unsigned i = 0; i < N * 16; i++)
                p[i] = Byte(gen());
            for (unsigned i = 0; i < N; i++)
                p[N * 16 + i] = Byte(116 + gen() % 3);
        }
    auto rows = route_rows({{4, 1, 2}, {1, 5, 4}, {0, 1, 2}, {4, 1, 2}}, experts, L);
    std::vector<Vec> incumbent;
    for (size_t r = 0; r < rows.z.size(); ++r)
        incumbent.push_back(mixture(rows.logits[r], rows.bias, 3, 3.16f, rows.z[r], H, 16, Layout::planar,
                                    [&](unsigned id) -> std::span<const Byte> { return bank[id]; }));
    std::vector<unsigned> fetched(experts);
    Ids order;
    auto swept = mixture_sweep(rows.routes, rows.z, 3.16f, H, 16, Layout::planar,
                               [&](unsigned id) -> std::span<const Byte> {
                                   ++fetched[id];
                                   order.push_back(id);
                                   return bank[id];
                               });
    if (swept != incumbent)
        throw std::runtime_error("sweep differs from the row mixture");
    if (order != Ids{0, 1, 2, 4, 5} || *std::max_element(fetched.begin(), fetched.end()) != 1)
        throw std::runtime_error("sweep fetched an expert twice or out of order");
    std::vector<unsigned> cold(rows.routes.size());
    first_use_cold(rows.routes, [](unsigned id) { return id == 1; }, std::span(cold));
    if (cold != std::vector<unsigned>{2, 1, 1, 0})
        throw std::runtime_error("first-use cold counts");
    // A restored recurrent state replays the discarded row bit for bit.
    Recurrent<128, 64, 3, 4> gdp(40);
    auto taps = sample(40 * 704 * 4), a = sample(40), b = sample(40), gain = sample(2560);
    auto step = [&](const Vec &x) { return gdp.step(x, taps, sample(120), sample(40), a, b, sample(2560), gain); };
    step(sample(40 * 704));
    gdp.save(0);
    auto x = sample(40 * 704);
    auto first = gdp.step(x, taps, Vec(120, .25f), Vec(40, .5f), a, b, Vec(2560, .75f), gain);
    auto memory = gdp.memory.get(), history = gdp.history.get();
    step(sample(40 * 704));
    gdp.restore(0);
    auto again = gdp.step(x, taps, Vec(120, .25f), Vec(40, .5f), a, b, Vec(2560, .75f), gain);
    if (again != first || gdp.memory.get() != memory || gdp.history.get() != history)
        throw std::runtime_error("recurrent restore");
    std::cout << "sweep rows match the row mixture, 5 experts fetched once\n";
}
// Windowed verification against target-only decoding, with rollback.
void window_test() {
    using spec::DraftBudget;
    for (bool dynamic : {false, true})
        for (unsigned limit = 0; limit <= 5; limit++)
            for (unsigned wrong = 0; wrong <= 3; wrong++) {
                Ids state;
                unsigned cursor = 0, evaluated = 0;
                DraftBudget budget;
                budget.limit = limit;
                budget.dynamic = dynamic;
                unsigned rows_now = 0;
                auto y = greedy_window(
                    Vec{1.f}, 12, 11,
                    [&](std::span<const unsigned> inputs) {
                        std::vector<Vec> hidden;
                        for (auto id : inputs) {
                            state.push_back(id);
                            hidden.push_back(Vec{float(id + 1)});
                        }
                        evaluated += unsigned(inputs.size());
                        rows_now = unsigned(inputs.size());
                        return hidden;
                    },
                    [&](unsigned kept, unsigned total) {
                        if (!kept || kept > total || total != rows_now)
                            throw std::runtime_error("commit");
                        state.resize(state.size() - (total - kept));
                        Ids cold(total, wrong);
                        budget.observe(total, kept - 1, 1. + .2 * total, .5 * wrong, cold, .05);
                    },
                    [&](const Vec &, unsigned id) {
                        ++cursor;
                        return Vec{float(id + 1 + ((id % 4 == wrong && wrong != 0) ? 20 : 0))};
                    },
                    [&](Row x) { return Picked{unsigned(x[0]), x[0] > 20 ? .2 : .9}; }, budget, cursor);
                Ids committed;
                for (unsigned id = 1; id <= 10; id++)
                    committed.push_back(id);
                if (y != Ids{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11} || state != committed || cursor > state.size())
                    throw std::runtime_error("window verification");
                if (!limit && (evaluated != 10 || budget.drafted))
                    throw std::runtime_error("target-only window");
            }
    // Cold first uses and rejected drafts price a draft out.
    DraftBudget costly;
    costly.dynamic = true;
    if (!costly.extend(0, 1))
        throw std::runtime_error("unpriced draft refused");
    for (int i = 0; i < 8; i++)
        costly.observe(4, 0, 1, 3, Ids{0, 3, 3, 3}, .1);
    if (costly.extend(0, 1) || costly.refused != 1)
        throw std::runtime_error("costly draft admitted");
    // A cheap marginal row with accepted drafts keeps drafting to the limit.
    DraftBudget cheap;
    cheap.dynamic = true;
    cheap.observe(1, 0, 1, 0, Ids{0}, -1);
    for (int i = 0; i < 8; i++)
        cheap.observe(4, 3, 1.3, 0, Ids{0, 0, 0, 0}, .01);
    if (!cheap.extend(0, 1) || !cheap.extend(2, .9) || cheap.extend(3, .9) || !cheap.keep(1, .9) ||
        cheap.keep(1, .01) || cheap.dropped != 1)
        throw std::runtime_error("cheap draft budget");
    // A fixed budget never looks at prices.
    DraftBudget fixed;
    for (int i = 0; i < 8; i++)
        fixed.observe(4, 0, 1, 3, Ids{0, 3, 3, 3}, .1);
    if (!fixed.extend(2, 0) || fixed.extend(3, 1) || !fixed.keep(3, 0))
        throw std::runtime_error("fixed draft budget");
    std::cout << "window parity with rollback, draft budget prices\n";
}
#ifndef __HIPCC__
// The screened pick is the first maximum of the full head on every row.
void screen_test() {
    constexpr unsigned rows = 16384, width = 256;
    std::mt19937 gen(11);
    std::vector<std::uint16_t> head(size_t(rows) * width);
    auto bf16 = [](float v) { return std::uint16_t(sf::f2u(v) >> 16); };
    for (unsigned r = 0; r < rows; r++) {
        // A few rows carry most of the mass, as a trained head does.
        const float gain = r % 997 == 0 || r == 7 ? 4.f : .25f;
        for (unsigned j = 0; j < width; j++)
            head[size_t(r) * width + j] = bf16(gain * float(int(gen() % 513) - 256) / 256);
    }
    // Rows 7 and 100 tie everywhere, so the first one must win a tie.
    std::copy_n(head.begin() + 7 * width, width, head.begin() + 100 * width);
    auto bytes = std::as_bytes(std::span(head));
    weight::Slice slice{weight::memory_source(bytes), {0, bytes.size()}};
    ScreenedHead screen(slice, rows, width, 4);
    Buffer<std::uint16_t> device(head);
    std::uint64_t kept = 0, peaked = 0;
    for (unsigned trial = 0; trial < 96; trial++) {
        Vec x(width);
        const unsigned anchor = trial % 3 == 0 ? 7 : trial % 3 == 1 ? (gen() % 16) * 997 : gen() % rows;
        for (unsigned j = 0; j < width; j++)
            x[j] = sf::u2f(unsigned(head[size_t(anchor) * width + j]) << 16) * (trial % 3 == 2 ? .1f : 1.f) +
                   float(int(gen() % 65) - 32) / (trial % 3 == 2 ? 8.f : 256.f);
        Buffer<> in(x), out(rows);
        matvec<Layout::bf16><<<rows, 256>>>(device.p, in.p, out.p, width, rows, -1.f);
        auto logits = out.get();
        unsigned best = 0;
        double mass = 0;
        for (unsigned r = 1; r < rows; r++)
            if (logits[r] > logits[best])
                best = r;
        for (unsigned r = 0; r < rows; r++)
            mass += std::exp(double(logits[r]) - logits[best]);
        if (trial % 3 == 0 && (best != 7 || logits[7] != logits[100]))
            throw std::runtime_error("tie fixture");
        auto picked = screen.pick(x, true);
        if (!picked.screened)
            continue;
        // Peaked rows are the ones a decode step produces. Flat rows only check identity.
        if (trial % 3 != 2) {
            kept += picked.ids.size();
            ++peaked;
        }
        if (picked.id != best)
            throw std::runtime_error("screened argmax differs from the full head");
        if (!(picked.confidence > 0) || picked.confidence > 1 / mass * (1 + 1e-6))
            throw std::runtime_error("screened confidence overstates the full head");
    }
    const auto screened = screen.picks - screen.fallbacks;
    std::cout << "screened picks " << screened << " of " << screen.picks << ", peaked rows keep "
              << double(kept) / double(std::max<std::uint64_t>(1, peaked)) << " of " << rows << " rows\n";
    if (screened < 64 || peaked < 48 || kept > peaked * (rows / 100))
        throw std::runtime_error("the screen did not prune 99% of the rows");
}
#endif
#ifdef STRIX_ROW_TIERSTREAM
namespace nc = strix::nemochonk;
constexpr size_t unit = nc::recipe::unit_bytes;
constexpr auto gib = nc::recipe::GiB;
// One layer of three rows whose routes overlap: the held union, the exported
// union and the direct mixture agree, with disjoint device and host homes.
void tier_sweep_test(const std::string &path) {
    auto live = [](unsigned j) { return 511 - 55 * j; };
    std::vector<Ids> ids(3);
    for (unsigned j = 0; j < 10; j++) {
        ids[0].push_back(live(j));
        ids[1].push_back(j < 5 ? live(j) : 300 + j);
        ids[2].push_back(j < 5 ? 3 + j : live(j));
    }
    auto rows = route_rows(ids, 512, 1536);
    std::ifstream file(path + ".bin", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<Byte> data(unit);
    std::vector<Vec> ref(3);
    for (size_t r = 0; r < 3; r++)
        // The periodic fixture rows share a sign, so some inputs clamp every
        // hidden unit to zero. Redraw until the row has an output to compare.
        for (unsigned draw = 0;; draw++) {
            ref[r] = mixture(rows.logits[r], rows.bias, 10, 3.16f, rows.z[r], 7168, 16, Layout::planar,
                             [&](unsigned id) -> std::span<const Byte> {
                                 file.seekg(id * unit);
                                 file.read(reinterpret_cast<char *>(data.data()), unit);
                                 return data;
                             });
            if (std::any_of(ref[r].begin(), ref[r].end(), [](float x) { return x != 0; }))
                break;
            if (draw == 32)
                throw std::runtime_error("empty reference");
            rows.z[r] = sample(1536);
        }
    TierOptions opts;
    opts.pinned = 2 * gib;
    opts.rows = 3;
    opts.landings = 16;
    GatedSite site(unit, 512);
    site.banks.push_back(nc::open_bank(path, opts, 1, 3 * gib, 3 * gib));
    auto &bank = *site.banks.front();
    if (bank.counts().overlap)
        throw std::runtime_error("the plan gave a device expert a host copy");
    Ids all;
    for (auto &row : rows.routes)
        all.insert(all.end(), row.ids.begin(), row.ids.end());
    Ids distinct = all;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    auto flags = bank.on_device();
    std::uint64_t absent = 0;
    for (auto id : distinct)
        absent += !bank.present(flags, 0, id);
    // DG_PREFILL_HOT_PROTECT_PCT=60 protects the most recent 60% of the residents.
    auto hot = bank.residents();
    hot.resize(hot.size() * 60 / 100);
    // Prompt rows: the union is held once, in borrowed slots.
    bank.predict(0, distinct);
    GatedUnion held{site, 0};
    if (mixture_sweep(rows.routes, rows.z, 3.16f, 7168, 16, Layout::planar, held) != ref)
        throw std::runtime_error("held union differs from the direct mixture");
    auto after = bank.counts();
    flags = bank.on_device();
    const auto lost = std::count_if(hot.begin(), hot.end(), [&](size_t key) { return !flags[key]; });
    std::cout << "union " << distinct.size() << " absent " << absent << " copied " << after.held_units
              << " file reads " << after.held_file_reads << " landings " << after.landing_issued << " promoted "
              << after.landing_promoted << " cold residents traded " << after.held_evicted
              << " hot residents lost " << lost << " of " << hot.size() << " write-back "
              << after.held_writeback_bytes << " B\n";
    if (after.held_units != absent || after.held_file_reads + after.landing_promoted > absent)
        throw std::runtime_error("an expert of the union was copied or read twice");
    if (hot.empty() || lost || after.held_evicted > 16 || after.held_writeback_bytes || after.d2h_bytes)
        throw std::runtime_error("the held union displaced a hot resident or copied an expert to the host");
    // Decode windows: one export carries the rows.
    GatedUnion exported{site, 0};
    exported.begin(all, 3);
    auto window = mixture_sweep(rows.routes, rows.z, 3.16f, 7168, 16, Layout::planar, exported);
    exported.end();
    if (window != ref)
        throw std::runtime_error("exported union differs from the direct mixture");
    // A single row still matches after the multi-row export.
    auto single = mixture(rows.logits[0], rows.bias, 10, 3.16f, rows.z[0], 7168, 16, Layout::planar,
                          GatedRow{site, 0});
    // Hot-pin and transient prefill keep the host block of a promoted expert
    // as a clean shadow that TierStream reclaims without a copy.
    auto last = bank.counts();
    std::cout << "device " << last.device << " host " << last.host << " file " << last.file
              << " reclaimable host shadows " << last.overlap << " expert D2H " << last.d2h_bytes << " B\n";
    if (single != ref[0] || last.d2h_bytes || bank.finish() != 0)
        throw std::runtime_error("row parity or expert D2H");
    if (!last.device || last.overlap > last.device)
        throw std::runtime_error("tier census");
    std::cout << "held and exported unions match, no hot resident lost, expert D2H 0 B\n";
}
// Without hot-pin shadows and without clean copies no expert is in both
// device and host memory, whatever the windows promote and evict.
void tier_exclusive_test(const std::string &path) {
    std::ifstream file(path + ".bin", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<Byte> data(unit);
    TierOptions opts;
    opts.pinned = 2 * gib;
    opts.rows = 3;
    opts.clean_copies = 0;
    GatedSite site(unit, 512);
    site.banks.push_back(nc::open_bank(path, opts, 1, 3 * gib, 3 * gib));
    auto &bank = *site.banks.front();
    auto first = bank.counts();
    std::uint64_t peak = first.overlap, compared = 0;
    for (unsigned w = 0; w < 8; w++) {
        // Five populated experts and five fresh ones per row, so every window promotes and evicts.
        std::vector<Ids> ids(3);
        for (unsigned r = 0; r < 3; r++)
            for (unsigned j = 0; j < 10; j++)
                ids[r].push_back(j < 5 ? 511 - 55 * ((w + r + j) % 10) : 20 + 37 * w + 11 * r + j);
        auto rows = route_rows(ids, 512, 1536);
        Ids all;
        for (auto &row : rows.routes)
            all.insert(all.end(), row.ids.begin(), row.ids.end());
        GatedUnion exported{site, 0};
        exported.begin(all, 3);
        auto window = mixture_sweep(rows.routes, rows.z, 3.16f, 7168, 16, Layout::planar, exported);
        exported.end();
        for (size_t r = 0; r < 3; r++) {
            auto ref = mixture(rows.logits[r], rows.bias, 10, 3.16f, rows.z[r], 7168, 16, Layout::planar,
                               [&](unsigned id) -> std::span<const Byte> {
                                   file.seekg(id * unit);
                                   file.read(reinterpret_cast<char *>(data.data()), unit);
                                   return data;
                               });
            if (window[r] != ref)
                throw std::runtime_error("exported union differs from the direct mixture");
            compared += std::any_of(ref.begin(), ref.end(), [](float x) { return x != 0; });
        }
        peak = std::max(peak, bank.counts().overlap);
    }
    auto last = bank.counts();
    std::cout << "device " << first.device << " -> " << last.device << " host " << first.host << " -> "
              << last.host << " file " << first.file << " -> " << last.file << " overlap peak " << peak
              << " disk reads " << last.disk_reads << " expert D2H " << last.d2h_bytes << " B\n";
    if (!compared || !last.disk_reads)
        throw std::runtime_error("the windows did not exercise the tiers");
    if (peak || !last.device || !last.host)
        throw std::runtime_error("an expert is in both device and host memory");
    bank.finish();
    std::cout << "8 windows, device and host residents disjoint\n";
}
// One routed row over the sparse bank. The ten positive logits outrank all
// other experts and are strictly increasing in j.
struct TierRow {
    Vec logits = Vec(512), bias = Vec(512), z = sample(1536), ref;
    std::ifstream file;
    std::vector<Byte> data = std::vector<Byte>(unit);
    explicit TierRow(const std::string &path) : file(path + ".bin", std::ios::binary) {
        for (unsigned j = 0; j < 10; ++j)
            logits[511 - 55 * j] = 2.f + float(j) / 8.f;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        ref = mix([&](unsigned id) { return fetch(id); });
        if (std::none_of(ref.begin(), ref.end(), [](float x) { return x != 0; }))
            throw std::runtime_error("empty reference");
    }
    std::span<const Byte> fetch(unsigned id) {
        file.seekg(std::streamoff(id * unit));
        file.read(reinterpret_cast<char *>(data.data()), unit);
        return data;
    }
    template <class Fetch> Vec mix(Fetch &&fetch, RouteWork *keep = nullptr) {
        return mixture(logits, bias, 10, 3.16f, z, 7168, 16, Layout::planar, std::forward<Fetch>(fetch), keep);
    }
};
void tier_test(const std::string &path) {
    TierRow row(path);
    // Independent Phase 3 CPU matrix decoder.
    Vec cpu(row.z.size());
    double sum = 0;
    for (unsigned j = 0; j < 10; ++j)
        sum += 1 / (1 + std::exp(-double(row.logits[511 - 55 * j])));
    for (int j = 9; j >= 0; --j) {
        auto id = 511 - 55 * j;
        auto expert = moe::latent::planar_experts({5632, 1536, 7168, 1, 1, 3.16f, 1e-5f, 16}, row.fetch(id))[0];
        auto h = expert.w1.apply(row.z, 7168);
        for (auto &v : h) {
            v = 16 * std::tanh(std::max(v, 0.f) / 16);
            v *= v;
        }
        auto y = expert.w2.apply(h, 1536);
        for (unsigned i = 0; i < cpu.size(); ++i)
            cpu[i] += float(3.16 / sum / (1 + std::exp(-double(row.logits[id]))) * y[i]);
    }
    float error = 0;
    for (unsigned i = 0; i < cpu.size(); ++i)
        error = std::max(error, std::abs(cpu[i] - row.ref[i]));
    std::cout << "CPU max absolute error " << error << "\n";
    if (!(error < 1e-6f))
        throw std::runtime_error("CPU oracle mismatch");
    TierOptions opts;
    opts.pinned = 2 * gib;
    opts.save = path + ".seed";
    for (int pass = 0; pass < 2; ++pass) {
        GatedSite site(unit, 512);
        site.banks.push_back(nc::open_bank(path, opts, 1, 3 * gib, 3 * gib));
        if (row.mix(GatedRow{site, 0}) != row.ref || site.banks.front()->finish() != 0)
            throw std::runtime_error("DG parity or expert D2H");
        opts.seed = opts.save;
    }
#ifdef __HIPCC__
    // Rank-local descriptors, then each rank's slice of the complete one.
    for (bool sliced : {false, true}) {
        GatedSite pair(unit, 512);
        for (unsigned rank = 0; rank < 2; ++rank)
            pair.banks.push_back(
                nc::open_bank(sliced ? path : path + std::to_string(rank), {}, 1, 2 * gib, 2 * gib, rank, 2, 2));
        if (row.mix(GatedRow{pair, 0}) != row.ref || pair.banks[0]->finish() || pair.banks[1]->finish())
            throw std::runtime_error("EP2 parity or expert D2H");
    }
    std::cout << "EP2 local ranks match\n";
#endif
    std::cout << "512 experts, cold and seeded parity, expert D2H 0 B\n";
}
#ifdef __HIPCC__
// Captured segments against direct launches. The first row captures one
// segment per route. Equal calls at stable addresses then replay them.
void graph_test(const std::string &path) {
    TierRow row(path);
    for (unsigned world : {1U, 2U}) {
        GatedSite site(unit, 512);
        const auto share = (world == 1 ? 5 : 3) * gib / 2;
        for (unsigned rank = 0; rank < world; ++rank)
            site.banks.push_back(nc::open_bank(path, {}, 1, share, share, rank, world, world));
        RouteWork work(512, 10, row.z.size(), 7168);
        if (row.mix(GatedRow{site, 0}, &work) != row.ref)
            throw std::runtime_error("direct launch parity");
        site.capture(1);
        for (int pass = 0; pass < 4; ++pass)
            if (row.mix(GatedRow{site, 0}, &work) != row.ref)
                throw std::runtime_error("hit graph parity");
        // A workspace at other addresses is a different launch and captures again.
        if (row.mix(GatedRow{site, 0}) != row.ref)
            throw std::runtime_error("hit graph recapture parity");
        if (site.captured != 20 || site.replayed != 30)
            throw std::runtime_error("hit graph counts");
        for (auto &bank : site.banks)
            if (bank->finish())
                throw std::runtime_error("expert D2H");
    }
    std::cout << "hit graphs match direct launches bitwise, captured 20 replayed 30 per site\n";
}
#endif
#ifdef STRIX_ROW_EP2
// One rank of two processes on a host link. Each holds its slice of the bank
// and must reproduce the bits of a process that holds every expert.
void pair_test(const std::string &path, unsigned rank, const std::string &spec) {
    TierRow row(path);
    GatedSite site(unit, 512);
    site.banks.push_back(nc::open_bank(path, {}, 1, 5 * gib / 2, 5 * gib / 2, rank, 2));
    dist::PairOptions wait;
    wait.timeout = std::chrono::seconds(60);
    auto opened = dist::open_pair(spec, rank, wait);
    exec::ep_rows::SlotLink link(*opened.host, rank, 512, 10, row.z.size());
    site.join = [&](std::span<const unsigned> ids, std::span<float> slots) { link.join(ids, slots); };
    RouteWork work(512, 10, row.z.size(), 7168);
    constexpr unsigned rows = 6;
    for (unsigned i = 0; i < rows; ++i) {
#ifdef __HIPCC__
        if (i == rows / 2)
            site.capture(1);
#endif
        if (row.mix(GatedRow{site, 0}, &work) != row.ref)
            throw std::runtime_error("EP2 link parity");
    }
    const auto frame = sizeof(exec::ep_rows::SlotHeader) + 10 * row.z.size() * sizeof(float);
    if (site.banks[0]->finish() || link.bytes() != 2 * rows * frame)
        throw std::runtime_error("EP2 link traffic or expert D2H");
    std::cout << "EP2 rank " << rank << " over " << opened.host->name() << ": " << rows
              << " rows bitwise equal to one node, wire " << link.bytes() << " B, graph replays " << site.replayed
              << "\n";
}
#endif
// Host planning only. Every byte the trunk and the fixed state do not need
// must reach resident expert slots, and the plan must stay inside the pool.
void uma_test() {
    serve::Json::Array sources, layers;
    for (unsigned l = 0; l < nc::recipe::layers; ++l) {
        auto source = serve::Json::object(), part = serve::Json::object(), layer = serve::Json::object();
        source.set("path", "moe-" + std::to_string(l) + ".bin");
        source.set("align", 4096);
        part.set("name", "expert");
        part.set("source", int(l));
        part.set("format", "x-nemochonk-mxfp4-e8m0");
        part.set("offset", 0);
        part.set("stride", std::int64_t(unit));
        part.set("bytes", std::int64_t(unit));
        layer.set("index", int(l));
        layer.set("kind", "moe");
        layer.set("n_units", int(nc::recipe::experts));
        layer.set("top_k", int(nc::recipe::top_k));
        layer.set("parts", serve::Json::Array{part});
        sources.push_back(source);
        layers.push_back(layer);
    }
    auto complete = serve::Json::object();
    complete.set("schema", "strix-stream/desc-v1");
    complete.set("engine", "nemochonk");
    complete.set("unit_align", 256);
    complete.set("sources", sources);
    complete.set("layers", layers);
    const auto every = complete.dump();
    const uint64_t state = gib + (64ULL << 20);
    // Residents over the ranks one node holds, for its free memory and trunk.
    auto residents = [&](uint64_t free, uint64_t trunk, unsigned world, unsigned ranks) {
        auto split = split_memory({free, free, state, 2 * gib, trunk, ranks, true});
        uint64_t total = 0;
        for (unsigned rank = 0; rank < ranks; ++rank) {
            auto doc = serve::parse_json(every);
            const unsigned held = nc::recipe::experts / world;
            if (slice_units(doc, rank * held, held) != (world > 1))
                throw std::runtime_error("descriptor slice");
            auto text = doc.dump();
            ts_desc *d = nullptr;
            checked(ts_desc_from_json(text.data(), text.size(), &d));
            std::unique_ptr<ts_desc, decltype(&ts_desc_free)> desc(d, ts_desc_free);
            tierstream::ResidencySeed seed;
            seed.units.assign(nc::recipe::layers, held);
            ts_budget budget{};
            ts_options options{};
            ts_plan *p = nullptr;
            checked(nc::plan_bank(d, seed, {}, nc::recipe::layers, split.device_per_rank, split.host_per_rank, rank,
                                  world, ranks, budget, options, &p));
            std::unique_ptr<ts_plan, decltype(&ts_plan_free)> plan(p, ts_plan_free);
            ts_plan_totals totals{};
            ts_plan_get_totals(p, &totals);
            const uint64_t keys = uint64_t(nc::recipe::layers) * held;
            if (totals.n_pinned || totals.n_resident + totals.n_disk != keys)
                throw std::runtime_error("UMA tiers");
            // The arena and its margin fit the share. Residents and the spare
            // slots of the layers and the route ring then fill it up to the
            // reset slot, the staging buffers and one slot of rounding.
            const auto planned = totals.peak_device_bytes + totals.margin_bytes;
            const auto margin = 2 * gib / ranks;
            const uint64_t spares = 2 * nc::recipe::layers + 2 * nc::recipe::top_k + 1;
            if (planned > split.device_per_rank || totals.margin_bytes > margin ||
                totals.margin_bytes < margin - 2 * unit)
                throw std::runtime_error("UMA plan exceeds its share");
            if (totals.n_resident + 1 < keys &&
                split.device_per_rank - margin - (totals.n_resident + spares) * unit >= 3 * unit)
                throw std::runtime_error("UMA plan leaves resident slots unused");
            total += totals.n_resident;
        }
        // The shares, the cache and the fixed state never exceed free memory.
        if (split.projection_cache + uint64_t(ranks) * split.device_per_rank + state + 2 * gib > free)
            throw std::runtime_error("UMA split exceeds the node");
        return total;
    };
    // A 128 GB node reports about 124 GiB. Leave what a loaded desktop keeps.
    const uint64_t node = 120 * gib, step = 8 * gib;
    uint64_t larger = 0;
    for (uint64_t trunk : {44 * gib, 36 * gib, 28 * gib}) {
        const auto one = residents(node, trunk, 1, 1), local = residents(node, trunk, 2, 2),
                   paired = residents(node, trunk, 2, 1);
        std::cout << "trunk " << trunk / gib << " GiB: residents one node " << one << ", two local ranks " << local
                  << ", one paired rank " << paired << " of " << nc::recipe::keys / 2 << "\n";
        // A smaller trunk yields its unused cache bytes to resident slots.
        if (larger && one < larger + step / unit - 1)
            throw std::runtime_error("UMA trunk slack is not planned");
        // Two local ranks pay the spare slots twice and one margin together.
        if (one >= nc::recipe::keys || local > one || one - local > 2 * 96 || paired > nc::recipe::keys / 2 ||
            paired + 96 < one)
            throw std::runtime_error("UMA resident counts");
        larger = one;
    }
    // The pool is the smaller of device and host, and state is charged once.
    auto split = split_memory({100 * gib, 90 * gib, 2 * gib, 2 * gib, 30 * gib, 2, true});
    if (split.projection_cache != 30 * gib || split.device_per_rank != (86 * gib - 30 * gib) / 2 ||
        split.host_per_rank != 44 * gib)
        throw std::runtime_error("UMA split");
    for (auto bad :
         {TierMemory{gib, 8 * gib, gib, gib, gib, 1, true}, TierMemory{8 * gib, 3 * gib, gib, 2 * gib, gib, 1, true}}) {
        bool refused = false;
        try {
            (void)split_memory(bad);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        if (!refused)
            throw std::runtime_error("UMA split admitted no pool");
    }
    std::cout << "UMA planner fills every share\n";
}
// Host planning test: --ragged trims leading layers from the descriptor, so
// static recipe weights must be sliced from the same front offset rather than
// truncated from the tail. With 16 compacted layers, layer 0 of the remaining
// 21-layer descriptor gets weights[16] (100) and MTP (layer 20) keeps 170.
void ragged_weights_test() {
    nc::recipe::Limits full;
    if (full.weights.size() != 37 || full.weights[0] != 165 || full.weights[16] != 100 ||
        full.weights[32] != 115 || full.weights[36] != 170)
        throw std::runtime_error("unexpected NemoChonk recipe weight curve");

    const auto sliced = nc::slice_layer_weights(full.weights, 16, 21);
    if (sliced.size() != 21 || sliced.front() != full.weights[16] || sliced[15] != 100 ||
        sliced[16] != 115 || sliced.back() != 170)
        throw std::runtime_error("slice_layer_weights(16, 21) misaligned");

    const auto uncompacted = nc::slice_layer_weights(full.weights, 0, 37);
    if (uncompacted != full.weights)
        throw std::runtime_error("slice_layer_weights(0, 37) changed full weights");

    bool threw = false;
    try {
        (void)nc::slice_layer_weights(full.weights, 16, 22);
    } catch (const std::out_of_range &) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error("slice_layer_weights did not reject out-of-range offset+layers");

    constexpr unsigned kOffset = 16;
    constexpr unsigned kRemain = nc::recipe::layers - kOffset; // 21
    serve::Json::Array sources, layers;
    for (unsigned l = 0; l < kRemain; ++l) {
        auto source = serve::Json::object(), part = serve::Json::object(), layer = serve::Json::object();
        source.set("path", "moe-" + std::to_string(kOffset + l) + ".bin");
        source.set("align", 4096);
        part.set("name", "expert");
        part.set("source", int(l));
        part.set("format", "x-nemochonk-mxfp4-e8m0");
        part.set("offset", 0);
        part.set("stride", std::int64_t(unit));
        part.set("bytes", std::int64_t(unit));
        layer.set("index", int(l));
        layer.set("kind", "moe");
        layer.set("n_units", int(nc::recipe::experts));
        layer.set("top_k", int(nc::recipe::top_k));
        layer.set("parts", serve::Json::Array{part});
        sources.push_back(source);
        layers.push_back(layer);
    }
    auto doc = serve::Json::object();
    doc.set("schema", "strix-stream/desc-v1");
    doc.set("engine", "nemochonk");
    doc.set("unit_align", 256);
    doc.set("sources", sources);
    doc.set("layers", layers);
    const auto text = doc.dump();
    ts_desc *d = nullptr;
    checked(ts_desc_from_json(text.data(), text.size(), &d));
    std::unique_ptr<ts_desc, decltype(&ts_desc_free)> desc(d, ts_desc_free);

    tierstream::ResidencySeed seed;
    seed.units.assign(kRemain, nc::recipe::experts);
    TierOptions opts;
    opts.explicit_ram = true;
    ts_budget budget{};
    ts_options ts_opt{};
    ts_plan *p = nullptr;

    // Out-of-range offset must be rejected cleanly.
    if (nc::plan_bank(d, seed, opts, kRemain, 40 * gib, 32 * gib, 0, 1, 1, budget, ts_opt, &p, kOffset + 1) !=
        TS_E_INVALID)
        throw std::runtime_error("plan_bank accepted out-of-range layer_offset");

    checked(nc::plan_bank(d, seed, opts, kRemain, 40 * gib, 32 * gib, 0, 1, 1, budget, ts_opt, &p, kOffset));
    std::unique_ptr<ts_plan, decltype(&ts_plan_free)> plan(p, ts_plan_free);
    std::vector<unsigned> res(kRemain, 0);
    for (unsigned l = 0; l < kRemain; ++l)
        for (unsigned u = 0; u < nc::recipe::experts; ++u)
            if (ts_plan_unit_tier(p, int(l), int(u)) == TS_TIER_RESIDENT)
                ++res[l];

    // Bank 16 (index 0, weight 100) < bank 32 (index 16, weight 115) < MTP (index 20, weight 170).
    if (!(res[0] > 0 && res[0] < res[16] && res[16] < res[20]))
        throw std::runtime_error("ragged plan resident distribution misaligned: l0=" + std::to_string(res[0]) +
                                 " l16=" + std::to_string(res[16]) + " l20(MTP)=" + std::to_string(res[20]));
    // Layers 0..15 all share weight 100 (highest-averages differs by at most 1).
    for (unsigned l = 1; l < 16; ++l)
        if (res[l] + 1 < res[0] || res[0] + 1 < res[l])
            throw std::runtime_error("ragged layers 16..31 did not receive equal weight 100");
    std::cout << "ragged weights (offset=16, 21 layers): res[bank16]=" << res[0]
              << " res[bank32]=" << res[16] << " res[MTP36]=" << res[20] << "\n";
}
// Verify TierStream decode heat epoch_scale in both 1-token-per-pass (scale=1)
// and 1-token-per-layer (scale=gated_layers) modes against real DgCore decay.
void epoch_scale_test(const std::string &path) {
    static_assert(resolve_epoch_scale(37, true) == 1);
    static_assert(resolve_epoch_scale(37, false) == 37);
    static_assert(resolve_epoch_scale(21, true) == 1);
    static_assert(resolve_epoch_scale(21, false) == 21);
    static_assert(resolve_epoch_scale(0, true) == 0);
    static_assert(resolve_epoch_scale(0, false) == 0);

    constexpr unsigned kLayers = 4;
    constexpr unsigned kDecayTokens = 24; // exact fast_heat half-life
    auto query_freq = [&](GatedBank &bank, int target_g, int target_u) -> uint64_t {
        std::vector<ts_dg_unit> keys(kLayers * 512);
        std::vector<uint64_t> counts(kLayers * 512);
        uint32_t total = 0;
        checked(ts_dg_seed_order_counts(bank.context(), keys.data(), counts.data(), uint32_t(keys.size()), &total));
        for (uint32_t i = 0; i < total; ++i)
            if (keys[i].gated == target_g && keys[i].unit == target_u)
                return counts[i];
        throw std::runtime_error("target resident unit missing from ts_dg_seed_order_counts");
    };

    Buffer<unsigned> d_u(std::vector<unsigned>{0U});
    Buffer<unsigned> d_v(std::vector<unsigned>{1U});
    GateStream stream;

    // 1. Single-pass-per-token mode (ts_1pass): epoch_scale must be 1.
    uint64_t freq_1pass = 0;
    uint64_t freq_broken = 0;
    {
        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.single_pass_tokens = true;
        auto bank = nc::open_bank(path, opts, kLayers, 4 * gib, 4 * gib);
        if (bank->gated_layer_count() != kLayers || bank->epoch_scale() != 1U)
            throw std::runtime_error("1-pass mode expected epoch_scale=1, got " +
                                     std::to_string(bank->epoch_scale()));
        // Verify dynamic toggle (used by FlashFastCudaRunner::set_tierstream_bank).
        if (!bank->set_single_pass_tokens(false) || bank->epoch_scale() != kLayers ||
            !bank->set_single_pass_tokens(true) || bank->epoch_scale() != 1U)
            throw std::runtime_error("set_single_pass_tokens toggle failed");

        auto run_pass = [&](const Buffer<unsigned> &route) {
            bank->begin_pass(stream.stream, kLayers);
            for (unsigned l = 0; l < kLayers; ++l)
                bank->export_wait_layer(l, reinterpret_cast<const int32_t *>(route.p), 1, stream.stream);
            stream.join();
            bank->end_pass(stream.stream);
        };
        run_pass(d_u);
        for (unsigned step = 0; step < kDecayTokens; ++step)
            run_pass(d_v);
        freq_1pass = query_freq(*bank, bank->gated_layer(0), 0);
        bank->finish();
    }

    // 2. One-token-per-layer mode: epoch_scale must be gated_layers (4).
    // 24 model tokens = 24 * 4 = 96 layer tokens -> identical effective decay!
    uint64_t freq_per_layer = 0;
    {
        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.single_pass_tokens = false;
        auto bank = nc::open_bank(path, opts, kLayers, 4 * gib, 4 * gib);
        if (bank->gated_layer_count() != kLayers || bank->epoch_scale() != kLayers)
            throw std::runtime_error("per-layer mode expected epoch_scale=" + std::to_string(kLayers) + ", got " +
                                     std::to_string(bank->epoch_scale()));
        auto run_layer = [&](unsigned l, const Buffer<unsigned> &route) {
            bank->begin(l, route, {}, 1U);
            bank->end();
        };
        run_layer(0, d_u);
        for (unsigned step = 0; step < kDecayTokens * kLayers; ++step)
            run_layer(step % kLayers, d_v);
        freq_per_layer = query_freq(*bank, bank->gated_layer(0), 0);
        bank->finish();
    }

    // 3. Regression check: 1-pass mode with broken epoch_scale = kLayers decays 4x too slowly.
    {
        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.single_pass_tokens = false; // deliberately misconfigured for 1-pass
        auto bank = nc::open_bank(path, opts, kLayers, 4 * gib, 4 * gib);
        auto run_pass = [&](const Buffer<unsigned> &route) {
            bank->begin_pass(stream.stream, kLayers);
            for (unsigned l = 0; l < kLayers; ++l)
                bank->export_wait_layer(l, reinterpret_cast<const int32_t *>(route.p), 1, stream.stream);
            stream.join();
            bank->end_pass(stream.stream);
        };
        run_pass(d_u);
        for (unsigned step = 0; step < kDecayTokens; ++step)
            run_pass(d_v);
        freq_broken = query_freq(*bank, bank->gated_layer(0), 0);
        bank->finish();
    }

    std::cout << "epoch_scale decay after " << kDecayTokens << " tokens (4 layers): 1-pass(scale=1)=" << freq_1pass
              << " per-layer(scale=4)=" << freq_per_layer << " misconfigured-1pass(scale=4)=" << freq_broken << "\n";
    if (!freq_1pass || freq_1pass != freq_per_layer)
        throw std::runtime_error("1-pass (scale=1) and per-layer (scale=N) half-lives diverged");
    if (!(freq_1pass < freq_broken))
        throw std::runtime_error("scale=1 did not decay faster than misconfigured scale=N in 1-pass mode");
}
// PR-3 GPU verification:
// 1. seed = "auto" with atomic write + SHA & geometry validation (cold -> warm -> corrupt/mismatch fallback).
// 2. winpf strictly OFF by default; hint_window is a no-op until winpf.enable = true.
// 3. TSHPRIO1 capture -> real ts_open accepts valid prior, rejects altered checksum & mismatched descriptor.
void pr3_seed_prior_test(const std::string &path) {
    namespace fs = std::filesystem;
    TierRow row(path);
    const std::string auto_seed = path + ".residency";
    const std::string prior_path = path + ".tshprio1";
    const std::string bad_sha_prior = path + ".bad_sha.tshprio1";
    const std::string bad_desc_prior = path + ".bad_desc.tshprio1";
    std::error_code ec;
    fs::remove(auto_seed, ec);

    // 1a. Cold start with seed = "auto": no file yet -> cold start, atomic write on finish().
    tier::HintPriorDescriptor hp_desc;
    {
        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.seed = "auto";
        opts.policy = nc::tier_policy();
        // Verify default policy keeps winpf strictly OFF.
        if (opts.policy->winpf.enable)
            throw std::runtime_error("default NemoChonk TierPolicy must keep winpf.enable == false");
        GatedSite site(unit, 512);
        site.banks.push_back(nc::open_bank(path, opts, 1, 3 * gib, 3 * gib));
        auto &bank = *site.banks.front();
        if (bank.auto_seed_loaded())
            throw std::runtime_error("cold auto-seed unexpectedly reported loaded");
        if (bank.winpf_enabled())
            throw std::runtime_error("winpf must be OFF by default");
        const int32_t sym = 42;
        if (bank.hint_window(&sym, nullptr, 1U))
            throw std::runtime_error("hint_window must be a no-op while winpf is disabled");
        hp_desc = bank.hint_prior_descriptor();
        if (row.mix(GatedRow{site, 0}) != row.ref || bank.finish() != 0)
            throw std::runtime_error("auto-seed cold pass parity or D2H");
    }
    if (!fs::exists(auto_seed))
        throw std::runtime_error("seed=auto did not atomically write residency file");
    for (const auto &entry : fs::directory_iterator(fs::path(auto_seed).parent_path())) {
        if (entry.path().filename().string().find(".tmp.") != std::string::npos)
            throw std::runtime_error("leftover temporary file after atomic seed write");
    }

    // 1b. Warm start with seed = "auto": validates SHA + geometry and loads seed.
    {
        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.seed = "auto";
        GatedSite site(unit, 512);
        site.banks.push_back(nc::open_bank(path, opts, 1, 3 * gib, 3 * gib));
        auto &bank = *site.banks.front();
        if (!bank.auto_seed_loaded())
            throw std::runtime_error("warm auto-seed failed to load valid seed");
        if (row.mix(GatedRow{site, 0}) != row.ref || bank.finish() != 0)
            throw std::runtime_error("auto-seed warm pass parity or D2H");
    }

    // 1c. Bad SHA in auto-seed file: rejected gracefully (cold fallback) + overwritten atomically.
    {
        std::string text;
        {
            std::ifstream in(auto_seed);
            text.assign(std::istreambuf_iterator<char>(in), {});
        }
        const auto pos = text.find("sha256=");
        if (pos == std::string::npos || pos + 7 >= text.size())
            throw std::runtime_error("missing sha256 header in written auto-seed");
        text[pos + 7] = (text[pos + 7] == '0') ? '1' : '0';
        tier::atomic_write_file(auto_seed, text);

        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.seed = "auto";
        GatedSite site(unit, 512);
        site.banks.push_back(nc::open_bank(path, opts, 1, 3 * gib, 3 * gib));
        auto &bank = *site.banks.front();
        if (bank.auto_seed_loaded())
            throw std::runtime_error("auto-seed accepted corrupted SHA-256");
        if (row.mix(GatedRow{site, 0}) != row.ref || bank.finish() != 0)
            throw std::runtime_error("auto-seed bad-SHA fallback parity");
    }

    // 1d. Bad geometry in auto-seed file: rejected gracefully (cold fallback).
    {
        std::string text;
        {
            std::ifstream in(auto_seed);
            text.assign(std::istreambuf_iterator<char>(in), {});
        }
        const auto pos = text.find("experts=512");
        if (pos == std::string::npos)
            throw std::runtime_error("missing experts=512 header in written auto-seed");
        text.replace(pos, 11, "experts=256");
        tier::atomic_write_file(auto_seed, text);

        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.seed = "auto";
        GatedSite site(unit, 512);
        site.banks.push_back(nc::open_bank(path, opts, 1, 3 * gib, 3 * gib));
        if (site.banks.front()->auto_seed_loaded())
            throw std::runtime_error("auto-seed accepted mismatched geometry");
        site.banks.front()->finish();
    }

    // 2. Capture (token, layer, experts) -> TSHPRIO1 and test real ts_open accept/reject + winpf.
    tier::HintPriorRecorder recorder(1U, {512U});
    const std::uint32_t sample_experts[] = {511U, 456U, 401U, 346U, 291U, 236U, 181U, 126U, 71U, 16U};
    recorder.record(42, 0U, sample_experts);
    recorder.record(42, 0U, sample_experts);
    recorder.write_atomic(prior_path, hp_desc, 10U, "strix/gpu-pr3-test");

    // 2a. Valid TSHPRIO1 + winpf.enable = true: ts_open accepts, hint_window works, output bit-exact.
    {
        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.prior_path = prior_path;
        auto pol = nc::tier_policy();
        pol.winpf.enable = true;
        pol.winpf.prior = prior_path;
        pol.winpf.prior_layers = 1U;
        pol.winpf.prior_pmin = 0.5f;
        opts.policy = pol;
        GatedSite site(unit, 512);
        site.banks.push_back(nc::open_bank(path, opts, 1, 3 * gib, 3 * gib));
        auto &bank = *site.banks.front();
        if (!bank.winpf_enabled())
            throw std::runtime_error("winpf did not enable when policy.winpf.enable == true");
        const int32_t sym = 42;
        if (!bank.hint_window(&sym, nullptr, 1U))
            throw std::runtime_error("hint_window returned false when winpf enabled");
        if (row.mix(GatedRow{site, 0}) != row.ref || bank.finish() != 0)
            throw std::runtime_error("winpf+prior pass parity or D2H");
    }

    // 2b. Altered checksum in TSHPRIO1: real ts_open must reject.
    {
        auto bytes = recorder.encode(hp_desc, 10U, "strix/gpu-pr3-test");
        bytes.back() ^= 0xFFU;
        tier::atomic_write_file(bad_sha_prior, bytes);
        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.prior_path = bad_sha_prior;
        bool rejected = false;
        try {
            (void)nc::open_bank(path, opts, 1, 3 * gib, 3 * gib);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("ts_open accepted TSHPRIO1 with altered checksum");
    }

    // 2c. Mismatched descriptor identity in TSHPRIO1: real ts_open must reject.
    {
        auto wrong_desc = hp_desc;
        wrong_desc.gated_layers[0].parts[0].offset += 4096ULL;
        recorder.write_atomic(bad_desc_prior, wrong_desc, 10U, "strix/gpu-pr3-test");
        TierOptions opts;
        opts.pinned = 2 * gib;
        opts.prior_path = bad_desc_prior;
        bool rejected = false;
        try {
            (void)nc::open_bank(path, opts, 1, 3 * gib, 3 * gib);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("ts_open accepted TSHPRIO1 for a different descriptor");
    }

    std::cout << "PR-3 auto-seed (atomic + SHA/geometry validation) and TSHPRIO1 (ts_open accept/reject + winpf off-by-default) passed\n";
}
#endif
int main(int argc, char **argv) {
#ifdef STRIX_ROW_TIERSTREAM
    try {
        std::string test = argc > 1 ? argv[1] : "";
        if (argc == 3 && test == "tiers")
            return tier_test(argv[2]), 0;
        if (argc == 3 && test == "sweep-tiers")
            return tier_sweep_test(argv[2]), 0;
        if (argc == 3 && test == "exclusive-tiers")
            return tier_exclusive_test(argv[2]), 0;
#ifdef __HIPCC__
        if (argc == 3 && test == "graphs")
            return graph_test(argv[2]), 0;
#endif
#ifdef STRIX_ROW_EP2
        if (argc == 5 && test == "pair")
            return pair_test(argv[2], argv[3][0] == '1', argv[4]), 0;
#endif
        if (argc == 2 && test == "uma")
            return uma_test(), 0;
        if (argc == 2 && test == "ragged-weights")
            return ragged_weights_test(), 0;
        if (argc == 3 && test == "epoch-scale")
            return epoch_scale_test(argv[2]), 0;
        if (argc == 3 && test == "pr3-seed-prior")
            return pr3_seed_prior_test(argv[2]), 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
#endif
    if (argc != 2)
        return 2;
    std::string mode = argv[1];
    if (mode == "gdp")
        gdp_test();
    else if (mode == "dsa") {
        dsa_test();
        boundary_test();
    } else if (mode == "moe")
        moe_test();
    else if (mode == "mtp")
        mtp_test();
    else if (mode == "sweep")
        sweep_test();
    else if (mode == "window")
        window_test();
#ifndef __HIPCC__
    else if (mode == "screen")
        screen_test();
#endif
    else
        return 2;
}
