#include <strix/moe/prefill_plan.hpp>

#include <cstdio>

namespace {
using namespace strix::moe;
using D = HiddenDemand;
using R = ActivationRep;

constexpr PrefillShape nano{8192, 3072, 768, 4096, 4096, 512, 10, 8192,
                            true, true, PrefillBackend::cuda};
static_assert(plan_prefill(nano).peak_bytes == 847577088);
static_assert(resolve_hidden(D::logits_last, R::fp16, 99).hidden_rows == 1);
static_assert(plan_windows(8192, 256).up_proj == 2048);

#define CHECK(expr) do { if (!(expr)) { std::printf("line %d failed: %s\n", __LINE__, #expr); return false; } } while (false)

bool demands() {
    constexpr R reps[]{R::fp32, R::fp16, R::bf16, R::q8_1};
    for (auto rep : reps) {
        for (unsigned mask = 0; mask < 16; ++mask) {
            const auto d = static_cast<D>(mask);
            const auto p = resolve_hidden(d, rep, 37);
            CHECK(p.rep == rep);
            CHECK(p.hidden_rows == ((mask & 8) ? 37U : (mask & 1)));
            CHECK(p.prenorm_rows == ((mask & 4) ? 37U : 0U));
            CHECK(p.tap_planes == ((mask & 2) ? 3U : 0U));
            const auto empty = resolve_hidden(d, rep, 0);
            CHECK(!empty.hidden_rows && !empty.prenorm_rows && !empty.tap_planes);
        }
    }
    CHECK(has_demand(D::vision_merge | D::mtp_taps_3, D::mtp_taps_3));
    CHECK(!has_demand(D::none, D::vision_merge));
    return true;
}

bool windows() {
    CHECK(!plan_windows(0).outer && !plan_windows(4097, 128).outer);
    CHECK(!plan_windows(8192, 0).outer && !plan_windows(8192, 4096).outer);
    constexpr unsigned chunks[]{128, 4096, 6144, 8192};
    for (auto chunk : chunks) {
        const auto w = plan_windows(chunk, 128);
        CHECK(w.outer == chunk && w.router <= 4096 && w.up_proj <= 2048);
        constexpr std::uint64_t total = 17299;
        std::uint64_t pos = 0;
        while (pos < total) {
            const auto outer = w.next(pos, total, w.outer);
            CHECK(outer.rows && outer.offset == pos);
            const auto end = pos + outer.rows;
            while (pos < end) {
                const auto router = w.next(pos, end, w.router);
                CHECK(router.rows && router.offset == pos);
                const auto stop = pos + router.rows;
                while (pos < stop) {
                    const auto up = w.next(pos, stop, w.up_proj);
                    CHECK(up.offset == pos && pos % 128 == 0 && up.rows && up.rows <= 2048);
                    pos += up.rows;
                }
                CHECK(pos == stop);
            }
            CHECK(pos == end);
        }
        CHECK(pos == total && !w.next(pos, total, w.outer).rows);
        CHECK(w.next(UINT64_MAX - 7, UINT64_MAX, w.outer).rows == 7);
    }
    return true;
}

bool layouts() {
    constexpr PrefillBackend backends[]{PrefillBackend::cuda, PrefillBackend::hip};
    for (auto backend : backends) {
        auto s = nano;
        s.backend = backend;
        const auto a = plan_prefill(s);
        CHECK(a.status == PrefillStatus::ok);
        CHECK(a.router == 8716288 && a.latent == 75497472);
        CHECK(a.up == 335544320 && a.down == 62914560);
        CHECK(a.shared_exp == 234881024 && a.taps == 150994944);
        CHECK(a.disjoint_bytes == 868548608 && a.saved_bytes == 20971520);
        CHECK(a.peak_bytes == 847577088);
        const auto g = plan_prefill(s, PrefillRoute::grouped_bf16);
        CHECK(g.status == PrefillStatus::ok && g.router == 8968196 && g.up == 199229440);
        CHECK(g.disjoint_bytes == 732485636 && g.peak_bytes == 711514116);
        s.tokens = UINT64_MAX;
        CHECK(plan_prefill(s).peak_bytes == a.peak_bytes);
        s.chunk_window = 4096;
        s.use_fp16_state = false;
        CHECK(plan_prefill(s).taps == a.taps);
        s.has_mtp = false;
        CHECK(plan_prefill(s).peak_bytes == a.peak_bytes - a.taps - a.shared_exp / 2);
    }
    // A single row with logits larger than up. Live ranges include
    // picks, one latent row, projection, max(logits, up) and down.
    auto s = PrefillShape{1, 3, 5, 2, 0, 17, 2, 4096, false, false, PrefillBackend::hip};
    const auto p = plan_prefill(s);
    CHECK(p.peak_bytes == 16 + 20 + 12 + 68 + 40);
    CHECK(p.saved_bytes == 20 + 16 && !p.shared_exp && !p.taps);
    s.tokens = 0;
    CHECK(plan_prefill(s).status == PrefillStatus::ok && !plan_prefill(s).peak_bytes);
    return true;
}

bool failures() {
    auto s = nano;
    s.top_k = s.experts + 1;
    CHECK(plan_prefill(s).status == PrefillStatus::invalid);
    s.top_k = 0;
    CHECK(plan_prefill(s).status == PrefillStatus::invalid);
    s = nano;
    s.chunk_window = 0;
    CHECK(plan_prefill(s).status == PrefillStatus::invalid);
    constexpr std::uint64_t PrefillShape::* fields[]{
        &PrefillShape::hidden, &PrefillShape::latent, &PrefillShape::inter,
        &PrefillShape::shexp_inter, &PrefillShape::experts};
    for (auto field : fields) {
        s = nano;
        s.*field = UINT64_MAX;
        const auto p = plan_prefill(s);
        CHECK(p.status == PrefillStatus::overflow && !p.peak_bytes && !p.disjoint_bytes);
    }
    // Individual products fit but the disjoint sum exceeds uint64_t.
    s = {1, 1, 1, UINT64_MAX / 4, 0, 1, 1, 1, false, false, PrefillBackend::cuda};
    CHECK(plan_prefill(s).status == PrefillStatus::overflow);
    s.inter -= 7;
    CHECK(plan_prefill(s).status == PrefillStatus::ok);
    return true;
}
} // namespace

int main() {
    if (!demands() || !windows() || !layouts() || !failures()) return 1;
    std::puts("PASS: demand, windows, scratch layouts, aliasing and overflow");
}
