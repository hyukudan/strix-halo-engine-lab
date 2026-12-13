#include "strix/moe/exact_grouped_workspace.hpp"
#include "strix/moe/exact_rows_plan.hpp"
#include "strix/moe/route_policy.hpp"
#include "strix/moe_slot_merge.hpp"
#include "strix/q51_known_rows.hpp"
#include "strix/spec/device_accept.hpp"
#include "moe_core/slot_sum.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix::moe;
constexpr std::uint32_t experts = 256U;
constexpr std::uint32_t native = 8U;
using Row = std::array<float, experts>;

struct Math {
    static float exp(float x) { return std::exp(x); }
};

constexpr RoutePolicy router{RouteScore::softmax, false, RouteKey::float_serial, RouteOrder::selection,
                             experts, native, 1U, 1U, true, true, 0.0F, 1.0F, RouteMath::gfx1151_v1};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template <class F>
void refuses(F call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected a refusal");
}
std::uint32_t bits(float x) { return std::bit_cast<std::uint32_t>(x); }

// Independent full-router softmax. Equal probabilities keep ascending expert IDs.
template <class T>
std::array<T, experts> softmax(const Row& z) {
    const T maximum = *std::max_element(z.begin(), z.end());
    std::array<T, experts> p{};
    for (unsigned i = 0; i < experts; ++i) p[i] = std::exp(static_cast<T>(z[i]) - maximum);
    auto tree = p;
    for (unsigned stride = experts / 2; stride; stride /= 2)
        for (unsigned i = 0; i < stride; ++i) tree[i] += tree[i + stride];
    for (auto& x : p) x /= tree[0];
    return p;
}

void compare(const Row& z, std::uint32_t k, NormScale mode) {
    const auto plan = resolve_expansion(native, k, experts, mode);
    std::array<std::uint32_t, kMaxExpandedTopK + 1U> ids;
    std::array<float, kMaxExpandedTopK + 1U> weights;
    ids.fill(0xdeadbeefU);
    weights.fill(-17.0F);
    RouteMass mass;
    route_rows_ref<Math>(router, z, {}, std::span{ids}.first(k), std::span{weights}.first(k), plan,
                         std::span{&mass, 1U});
    check(ids[k] == 0xdeadbeefU && weights[k] == -17.0F, "wrote across the route/shared-gate boundary");

    const auto p = softmax<float>(z);
    const auto precise = softmax<double>(z);
    std::array<std::uint32_t, experts> order{};
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) { return p[i] > p[j]; });
    float m0 = 0.0F, m1 = 0.0F;
    double d0 = 0.0, d1 = 0.0;
    for (unsigned j = 0; j < k; ++j) {
        check(ids[j] == order[j], "rank or tie order changed");
        m1 += p[order[j]];
        d1 += precise[order[j]];
        if (j + 1U == native) { m0 = m1; d0 = d1; }
    }
    const float alpha = mode == NormScale::eq4 ? m1 / m0 : 1.0F;
    const double ratio = mode == NormScale::eq4 ? d1 / d0 : 1.0;
    check(bits(mass.alpha) == bits(alpha), "wrong FP32 mass ratio");
    check(std::abs(mass.alpha - ratio) < 2e-6, "Eq. 4 differs from double precision");
    if (k == native) {
        std::array<std::uint32_t, native> incumbent_ids{};
        std::array<float, native> incumbent_weights{};
        route_select_ref(router, p, {}, incumbent_ids, incumbent_weights);
        for (unsigned i = 0; i < native; ++i)
            check(ids[i] == incumbent_ids[i] && bits(weights[i]) == bits(incumbent_weights[i]),
                  "native selection changed bits");
        check(!plan.active() && !expansion_identity(plan) && expansion_kernel_tag(plan).empty(),
              "native execution acquired a new identity");
    } else {
        check(bits(mass.trained) == bits(m0) && bits(mass.selected) == bits(m1), "wrong softmax masses");
    }
    double sum = 0.0;
    for (unsigned j = 0; j < k; ++j) {
        const auto i = order[j];
        check(bits(weights[j]) == bits((p[i] / m1) * alpha), "wrong FP32 normalization or cast order");
        check(std::abs(weights[j] - (precise[i] / d1) * ratio) < 1e-6, "wrong expert weight");
        sum += weights[j];
    }
    check(std::abs(sum - ratio) < 2e-6, "post-scale renormalization");
}

void probabilities() {
    Row uniform{}, skewed{}, peaked{}, near_ties{}, permuted{}, underflow{};
    for (unsigned i = 0; i < experts; ++i) {
        skewed[i] = std::sin(static_cast<float>(i) * 0.17F) * 5.0F - static_cast<float>(i) / 57.0F;
        near_ties[i] = i % 3U ? 1.0F : std::nextafter(1.0F, 2.0F);
        permuted[i] = i >= 248U ? std::log(4.0F) : i < 8U ? 0.0F : -64.0F;
        underflow[i] = i > 2U ? -10000.0F : -0.5F;
    }
    peaked.fill(std::numeric_limits<float>::lowest());
    peaked[218] = std::numeric_limits<float>::max();
    for (const auto* row : {&uniform, &skewed, &peaked, &near_ties, &permuted, &underflow})
        for (const auto width : {8U, 10U, 12U, 16U})
            for (const auto scale : {NormScale::none, NormScale::eq4}) compare(*row, width, scale);

    // Per-token, before reordering. The second row's head has the highest IDs.
    const auto plan = resolve_expansion(8, 16, experts, NormScale::eq4);
    auto sorted = router;
    sorted.math = RouteMath::native;
    sorted.order = RouteOrder::ascending_id;
    std::vector<float> logits(uniform.begin(), uniform.end());
    logits.insert(logits.end(), permuted.begin(), permuted.end());
    std::array<float, 32> w{};
    std::array<std::uint32_t, 32> ids{};
    std::array<RouteMass, 2> masses{};
    route_rows_ref<Math>(sorted, logits, {}, ids, w, plan, masses);
    check(masses[0].trained == 0.03125F && masses[0].selected == 0.0625F && masses[0].alpha == 2.0F,
          "uniform masses");
    // The FP32 prefix adds eight 0.1s, then eight 0.025s. Both round.
    check(std::abs(masses[1].alpha - 1.25F) < 1e-6F, "computed native prefix after sorting by ID");
    for (unsigned i = 0; i < 16U; ++i) {
        check(w[i] == 0.125F, "uniform scaled weight");
        check(ids[16U + i] == (i < 8U ? i : 240U + i), "sorted pair IDs");
        check(std::abs(w[16U + i] - (i < 8U ? 0.03125F : 0.125F)) < 1e-7F, "sorted pair weights");
    }
}

// Compare the flattened [row, slot] route and expert-grouped delivery with
// independent serial decisions. Different rows deliberately share experts,
// but have different prefix masses and different degrees of saturation.
void verify_rows(std::uint32_t rows, std::uint32_t k) {
    const auto plan = resolve_expansion(native, k, experts, NormScale::eq4);
    std::vector<float> logits(rows * experts);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned e = 0; e < experts; ++e) {
            const auto x = (e * 71U + r * 13U) % experts;
            logits[r * experts + e] = r % 5U == 0U ? 0.0F :
                r % 5U == 1U ? (x < 8U ? 8.0F : -80.0F) :
                static_cast<float>(x) / static_cast<float>(3U + r % 31U);
        }
    const unsigned pairs = rows * k;
    std::vector<std::uint32_t> ids(pairs), order(pairs);
    std::vector<float> weights(pairs);
    std::vector<RouteMass> mass(rows);
    route_rows_ref<Math>(router, logits, {}, ids, weights, plan, mass);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        return ids[a] == ids[b] ? a > b : ids[a] < ids[b];
    });
    constexpr unsigned channels = 17;
    const auto dot = [](unsigned r, unsigned e, unsigned c) {
        const auto v = (r * 7U + e * 31U + c * 83U) % 211U;
        return static_cast<float>(static_cast<int>(v) - 105) / 19.0F;
    };
    std::vector<float> raw(pairs * channels);
    for (auto pair : order)
        for (unsigned c = 0; c < channels; ++c)
            raw[pair * channels + c] = dot(pair / k, ids[pair], c);

    std::vector<std::uint32_t> serial(rows), verified(rows);
    for (unsigned r = 0; r < rows; ++r) {
        std::vector<std::uint32_t> one_id(k);
        std::vector<float> one_weight(k);
        RouteMass one;
        route_rows_ref<Math>(router, std::span{logits}.subspan(r * experts, experts), {}, one_id, one_weight,
                             plan, std::span{&one, 1U});
        check(bits(mass[r].trained) == bits(one.trained) && bits(mass[r].selected) == bits(one.selected) &&
              bits(mass[r].alpha) == bits(one.alpha), "verify row used another row's Eq. 4 masses");
        for (unsigned j = 0; j < k; ++j)
            check(ids[r * k + j] == one_id[j] && bits(weights[r * k + j]) == bits(one_weight[j]),
                  "verify row route differs from serial");
        std::array<float, channels> expected{}, actual{};
        for (unsigned c = 0; c < channels; ++c) {
            for (unsigned j = 0; j < k; ++j)
                expected[c] = std::fma(one_weight[j], dot(r, one_id[j], c), expected[c]);
            actual[c] = strix::moe_core::ordered_slot_sum(raw.data() + r * k * channels, weights.data() + r * k,
                                                         channels, c, k);
            check(bits(actual[c]) == bits(expected[c]) &&
                  strix::moe_slot_merge::bf16_rne(bits(actual[c])) == strix::moe_slot_merge::bf16_rne(bits(expected[c])),
                  "expert-grouped row differs from serial slot order");
        }
        const auto greedy = [](const auto& values) {
            return static_cast<unsigned>(std::max_element(values.begin(), values.end()) - values.begin());
        };
        serial[r] = greedy(expected);
        verified[r] = greedy(actual);
    }
    // Each verification window can reject at any depth, including row zero.
    // The correction (or the full-accept bonus) must be the serial prediction.
    if (rows <= 8U) {
        for (unsigned accepted = 0; accepted < rows; ++accepted) {
            auto draft = serial;
            if (accepted + 1U < rows) draft[accepted] = (draft[accepted] + 1U) % channels;
            const auto slot = strix::spec::device_accept_round(draft.data(), rows - 1U, verified.data(), nullptr, 0, 1);
            check(slot.accepted == accepted && slot.bonus == serial[accepted] && slot.next_input == serial[accepted] &&
                  std::equal(draft.begin(), draft.begin() + accepted, serial.begin()), "incorrect expanded verify prefix");
        }
    }
}

void invalid_inputs() {
    for (const auto width : {0U, 1U, 7U, 9U, 17U, 24U, UINT32_MAX})
        refuses([&] { (void)resolve_expansion(native, width, experts, NormScale::eq4); });
    refuses([] { (void)resolve_expansion(8, 16, 12, NormScale::none); });
    refuses([] { (void)resolve_expansion(8, 12, experts, NormScale::eq4, 10); });
    refuses([] { (void)resolve_expansion(0, 12, 0, NormScale::none); });
    refuses([] { (void)resolve_expansion(4, 10, 128, NormScale::none); });
    refuses([] { (void)resolve_expansion(8, UINT64_MAX, experts, NormScale::none); });
    const auto plan = resolve_expansion(8, 16, experts, NormScale::eq4);
    const auto plain = resolve_expansion(8, 16, experts, NormScale::none);
    check(expansion_identity(plan) != expansion_identity(plain), "plain and scaled targets alias");
    const auto tag = expansion_kernel_tag(plan);
    check(expansion_kernel_matches("hip.moe_route" + tag + ".parallel", plan) &&
          !expansion_kernel_matches(tag, plain) && !expansion_kernel_matches(tag, {}) &&
          !expansion_kernel_matches(tag + tag, plan), "mixed kernel plan admitted");
    for (unsigned kind = 0; kind < 7U; ++kind) {
        auto wrong = router;
        wrong.math = RouteMath::native;
        if (kind == 0U) wrong.score = RouteScore::sigmoid;
        if (kind == 1U) wrong.score = RouteScore::sqrt_softplus;
        if (kind == 2U) wrong.n_group = 2;
        if (kind == 3U) wrong.selection_bias = true;
        if (kind == 4U) wrong.renorm_eps = 1e-20F;
        if (kind == 5U) wrong.scale = 2.0F;
        if (kind == 6U) wrong.renormalize = false;
        refuses([&] { (void)expanded_route_policy(wrong, plan); });
    }

    Row z{};
    std::array<std::uint32_t, 16> ids{};
    std::array<float, 16> weights{};
    refuses([&] { route_rows_ref<Math>(router, z, {}, std::span{ids}.first(15), weights, plan); });
    for (const auto bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                           -std::numeric_limits<float>::infinity()}) {
        z.back() = bad;
        refuses([&] { route_rows_ref<Math>(router, z, {}, ids, weights, plan); });
    }
    RouteMass mass;
    std::array<float, 16> p{};
    std::iota(ids.begin(), ids.end(), 0U);
    const auto finalize = [&] { return finalize_expanded_route(plan, experts, ids.data(), p.data(), weights.data(), mass); };
    check(!finalize(), "zero mass admitted");
    // A real 256-way softmax cannot have such a small top-eight mass.
    // Isolate the specified denominator floor with a synthetic ranked slice.
    p.fill(0x1p-30F);
    check(finalize() && mass.trained == 0x1p-27F && mass.selected == 0x1p-26F &&
          bits(mass.alpha) == bits(0x1p-26F / 1e-8F) && bits(weights[15]) == bits(0.0625F * mass.alpha),
          "Eq. 4 floor or multiply order differs");
    p.fill(0x1p-32F);
    check(!finalize(), "out-of-range alpha silently accepted");
    p.fill(0.03125F);
    p[15] = 0.0625F;
    check(!finalize(), "unranked probabilities admitted");
    p.fill(0.0625F);
    ids[15] = ids[0];
    check(!finalize(), "duplicate expert admitted");
    ids[15] = experts;
    check(!finalize(), "out-of-bank expert admitted");
    ids[15] = 15U;
    p[15] = std::numeric_limits<float>::quiet_NaN();
    check(!finalize(), "nonfinite mass admitted");
}

void commit_and_capacity() {
    namespace core = strix::moe_core;
    namespace merge = strix::moe_slot_merge;
    namespace csr = strix::q51_known_rows;
    constexpr unsigned hidden = 67U;
    std::array<float, 16U * hidden> raw{};
    std::array<float, 16U> weights{};
    for (unsigned j = 0; j < 16U; ++j) {
        weights[j] = j < 8U ? 0.125F : 0.03125F;
        for (unsigned c = 0; c < hidden; ++c) {
            const float dot = static_cast<float>(static_cast<int>(c * 13U + j * 7U) - 87) / 17.0F;
            raw[j * hidden + c] = c == 0U ? 1.0F : c == 1U ? (j < 8U ? 1.0F : -4.0F) : dot;
        }
    }
    for (unsigned k : {8U, 10U, 12U, 16U}) {
        for (unsigned c = 0; c < hidden; ++c) {
            float expected = 0;
            for (unsigned j = 0; j < k; ++j) expected = std::fma(weights[j], raw[j * hidden + c], expected);
            const float sum = core::ordered_slot_sum(raw.data(), weights.data(), hidden, c, k);
            check(bits(sum) == bits(expected), "slot order or tail differs");
            const auto committed = merge::bf16_rne(bits(sum));
            const auto reference = (bits(expected) + 0x7fffU + ((bits(expected) >> 16U) & 1U)) >> 16U;
            check(!merge::fails_commit(bits(sum), true) && committed == reference, "BF16 commit differs");
            const float shared = 0.75F;
            const auto combined = shared + std::bit_cast<float>(static_cast<std::uint32_t>(committed) << 16U);
            if (k == 16U && c < 2U) check(combined == (c ? 0.75F : 2.0F), "shared contribution scaled");
        }
    }
    check(merge::fails_commit(bits(core::ordered_slot_sum(nullptr, nullptr, hidden, 0, 17)), true),
          "excess merge width was truncated");
    check(csr::required_scratch_bytes(8, experts, 16) == 4864U &&
          csr::exact_union_layout(8, experts, 16).bytes == 2820U, "exact union workspace");
    for (const auto rows : {2U, 4U, 8U, 16U, 31U, 32U, 33U, 80U, 81U, 128U})
        check(csr::exact_union_layout(rows, experts, 16).bytes <= csr::required_scratch_bytes(rows, experts, 16),
              "exact union exceeds storage");
    refuses([] { (void)csr::scratch_layout(8, experts, 16); });  // narrow A8 producer
    refuses([] { (void)csr::required_scratch_bytes(8, experts, 17); });
    check(core::exact_plan_admitted(80, 16, experts) && !core::exact_plan_admitted(81, 16, experts),
          "fused plan assignment cap");
    const core::ExactGroupedGeometry g{2048U, 512U, experts, 16U};
    const auto full = g.fit(8192U, UINT64_MAX);
    check(full.chunk_rows == 4096U && g.fit(8192U, full.bytes - 1U).chunk_rows < 4096U, "grouped pair budget");
    check(g.fit(1U, g.bytes(1U) - 1U).chunk_rows == 0U, "short scratch accepted");
    refuses([&] { (void)g.fit(8U, full.bytes, 255U); });
}
}  // namespace

int main() {
    try {
        probabilities();
        for (const auto rows : {2U, 4U, 8U, 16U, 31U, 32U, 33U, 80U, 81U, 128U})
            for (const auto k : {10U, 12U, 16U}) verify_rows(rows, k);
        invalid_inputs();
        commit_and_capacity();
        std::cout << "MoE top-k expansion and Eq. 4 host checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
