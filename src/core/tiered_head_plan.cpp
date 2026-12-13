#include "strix/core/tiered_head_plan.hpp"

#include "core/screened_head.hpp"
#include "core/tiered_head_math.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace strix::core::tiered_head {
namespace {

namespace sh = screened_head;
namespace sf = weight::scalar_float;

template <class T>
void butterfly(T* v) noexcept {
    for (unsigned stride = 1U; stride < group; stride *= 2U)
        for (unsigned first = 0; first < group; first += 2U * stride)
            for (unsigned j = first; j < first + stride; ++j) {
                const T left = v[j], right = v[j + stride];
                v[j] = left + right;
                v[j + stride] = left - right;
            }
}

int level(double v, double step) noexcept {
    if (step == 0.0) return 1;
    const auto mag = 1 + 2 * static_cast<int>(std::min(3.0, std::abs(v) / (2.0 * step)));
    return v < 0.0 ? -mag : mag;
}

// The cold sign has a closed-form least-squares scale. For a hot group,
// alternate nearest odd levels with the optimal scale for those levels.
double fit(std::span<const double> v, bool hot) noexcept {
    double sum = 0.0;
    for (const double x : v) sum += std::abs(x);
    double step = sum / static_cast<double>(v.size());
    if (!hot || step == 0.0) return step;
    double peak = 0.0;
    for (const double x : v) peak = std::max(peak, std::abs(x));
    step = std::min(step * 0.4, peak / 7.0);
    for (unsigned pass = 0; pass < 3U; ++pass) {
        double dot = 0.0;
        int sq = 0;
        for (const double x : v) {
            const int q = level(x, step);
            dot += q * x;
            sq += q * q;
        }
        step = dot / sq;
    }
    return step;
}

struct Tier {
    unsigned local, rows, bits;
    std::size_t masks, scales;
};
Tier locate(const Layout& l, unsigned row) noexcept {
    if (row < l.hot) return {row, l.hot, 3U, 0U, 0U};
    return {row - l.hot, l.rows - l.hot, 1U, std::size_t{l.hot} * l.quads() * 12U,
            std::size_t{l.hot} * l.groups()};
}
std::size_t scale_index(Tier t, unsigned g) noexcept {
    return t.scales + std::size_t{t.bits == 3U ? g : g / 8U} * t.rows + t.local;
}

template <Format F>
bool pack_row(Plane& plane, unsigned row, const std::uint8_t* source, double gamma) {
    const auto t = locate(plane.layout, row);
    const bool hot = t.bits == 3U;
    const unsigned step = hot ? group : cold_group;
    double residual = 0.0, norm = 0.0, approx = 0.0;
    double block[cold_group];
    for (unsigned base = 0; base < plane.layout.width; base += step) {
        const unsigned n = std::min(step, plane.layout.width - base);
        for (unsigned j = 0; j < n; ++j) {
            const float w = detail::decode<F>(source, base + j);
            if (!detail::admitted_weight(w)) return false;
            norm += static_cast<double>(w) * w;
            block[j] = static_cast<double>(w) / group;
        }
        for (unsigned i = 0; i < n; i += group) butterfly(block + i);
        const auto bits = sf::bf16_encode(static_cast<float>(fit({block, n}, hot)));
        const double s = detail::scale_value(bits);
        plane.scales[scale_index(t, base / group)] = bits;
        for (unsigned j = 0; j < n; j += group) {
            std::uint32_t masks[3]{};
            for (unsigned k = 0; k < group; ++k) {
                const double v = block[j + k];
                const int q = hot ? level(v, s) : (v < 0.0 ? -1 : 1);
                const auto code = static_cast<unsigned>(q + (hot ? 7 : 1)) / 2U;
                for (unsigned b = 0; b < t.bits; ++b) masks[b] |= ((code >> b) & 1U) << k;
                const double reconstructed = q * s;
                approx += reconstructed * reconstructed;
                residual += (v - reconstructed) * (v - reconstructed);
            }
            for (unsigned b = 0; b < t.bits; ++b)
                plane.masks[t.masks + detail::mask_offset(t.rows, t.local, t.bits, (base + j) / group, b)] = masks[b];
        }
    }
    // q approximates Hw/32. ||w - Hq|| = sqrt(32) ||Hw/32 - q||.
    // Charge FP error to the norms, never only to the residual (which
    // can vanish). See docs/engine/tiered-head.md for the FP32 envelope.
    const double qnorm = std::sqrt(group * approx);
    plane.radii[row] = {sh::up_float(std::sqrt(group * residual) + 4.0 * gamma * (std::sqrt(norm) + qnorm)),
                        sh::up_float(qnorm * (1.0 + 4.0 * gamma))};
    return true;
}

template <class Fn>
decltype(auto) dispatch(Format format, Fn fn) {
    switch (format) {
        case Format::bf16: return fn.template operator()<Format::bf16>();
        case Format::f16: return fn.template operator()<Format::f16>();
        case Format::q8_0: return fn.template operator()<Format::q8_0>();
        case Format::q4_k: return fn.template operator()<Format::q4_k>();
        default: throw std::invalid_argument("unsupported tiered head format");
    }
}

std::vector<std::uint32_t> permutation(unsigned rows, std::span<const std::uint32_t> ids) {
    if (ids.empty()) return {};
    std::vector<std::uint8_t> seen(rows);
    std::vector<std::uint32_t> order;
    order.reserve(rows);
    for (auto id : ids) {
        if (id >= rows || seen[id]) throw std::invalid_argument("invalid hot token list");
        seen[id] = 1U;
        order.push_back(id);
    }
    for (unsigned i = 0; i < rows; ++i)
        if (!seen[i]) order.push_back(i);
    if (std::is_sorted(order.begin(), order.end())) return {};
    return order;
}

}  // namespace

Options resolve() {
    return {.enabled = envcfg::flag("STRIX_TIERED_HEAD", false, EnvFlagMatch::exact) &&
                       envcfg::flag("STRIX_SCREENED_HEAD", true, EnvFlagMatch::exact)};
}

std::size_t native_bytes(Format format, unsigned width) noexcept {
    if (!width || width > max_width || width % group) return 0;
    switch (format) {
        case Format::bf16:
        case Format::f16: return 2U * width;
        case Format::q8_0: return width / 32U * 34U;
        case Format::q4_k: return width % 256U ? 0U : width / 256U * 144U;
        default: return 0;
    }
}

bool supported(Shape shape) noexcept {
    const auto bytes = native_bytes(shape.format, shape.width);
    if (!bytes || !shape.rows || shape.rows >= (1U << 30U) || shape.row_bytes < bytes ||
        shape.row_bytes > std::numeric_limits<std::size_t>::max() / shape.rows ||
        !(shape.softcap == 0.0F || (shape.softcap > 0.0F && detail::admitted(shape.softcap)))) return false;
    switch (shape.order) {
        case Order::q8_block:
        case Order::q8_prefetch8: return shape.format == Format::q8_0;
        case Order::dense16:
        case Order::dense8: return true;
        case Order::dense8_fma: return shape.format == Format::bf16;
    }
    return false;
}

void fwht32(std::span<float, group> block) noexcept { butterfly(block.data()); }

std::size_t Plane::bytes() const noexcept {
    return (masks.size() + ids.size()) * sizeof(std::uint32_t) +
           scales.size() * sizeof(std::uint16_t) + radii.size() * sizeof(Radius);
}

int Plane::code(unsigned row, unsigned k) const noexcept {
    const auto t = locate(layout, row);
    int q = 0;
    for (unsigned b = 0; b < t.bits; ++b) {
        const auto word = masks[t.masks + detail::mask_offset(t.rows, t.local, t.bits, k / group, b)];
        q += ((word >> (k % group)) & 1U) ? (1 << b) : -(1 << b);
    }
    return q;
}

float Plane::scale(unsigned row, unsigned g) const noexcept {
    return detail::scale_value(scales[scale_index(locate(layout, row), g)]);
}

Plan pack(Shape shape, std::span<const std::uint8_t> weights, Options options,
          std::span<const std::uint32_t> hot_ids, unsigned threads) {
    if (!supported(shape) || weights.size() < shape.row_bytes * shape.rows)
        throw std::invalid_argument("invalid native tiered head image");
    Plan plan{shape, weights.first(shape.row_bytes * shape.rows), {}, Reason::disabled};
    if (!options.enabled) return plan;
    if (!options.shortlist || options.shortlist > max_shortlist || hot_ids.size() > shape.rows)
        throw std::invalid_argument("invalid tiered head selection");
    if (shape.softcap != 0.0F) {
        float previous = -std::numeric_limits<float>::infinity();
        for (unsigned i = 0; i < detail::finite_bf16; ++i) {
            const float y = sh::softcap_g(detail::cap_operand(i), shape.softcap);
            if (!std::isfinite(y) || y < previous) {
                plan.bypass = Reason::transform_guard;
                return plan;
            }
            previous = y;
        }
    }
    auto& p = plan.plane;
    p.ids = permutation(shape.rows, hot_ids);
    p.layout = {shape.rows, shape.width, hot_ids.empty() ? std::min(options.hot, shape.rows) :
                static_cast<unsigned>(hot_ids.size()), std::min(options.shortlist, shape.rows)};
    p.masks.resize(p.layout.words());
    p.scales.resize(p.layout.scales());
    p.radii.resize(shape.rows);
    const double gamma = sh::make_bound(shape.width).gamma;
    const unsigned workers = std::clamp(threads, 1U, std::min(shape.rows, 32U));
    std::vector<unsigned char> ok(workers, 1U);
    dispatch(shape.format, [&]<Format F>() {
        const auto build = [&](unsigned t) {
            const auto part = [&](unsigned i) { return static_cast<unsigned>(std::uint64_t{i} * shape.rows / workers); };
            const auto end = part(t + 1U);
            for (unsigned row = part(t); row < end; ++row) {
                const auto* source = weights.data() + p.token(row) * shape.row_bytes;
                if (!pack_row<F>(p, row, source, gamma)) {
                    ok[t] = 0;
                    break;
                }
            }
        };
        std::vector<std::jthread> pool;
        for (unsigned t = 1; t < workers; ++t) pool.emplace_back(build, t);
        build(0);
    });
    if (std::find(ok.begin(), ok.end(), 0) != ok.end()) {
        p = {};
        plan.bypass = Reason::weight_guard;
    }
    return plan;
}

Filter filter(const TokenSamplingPolicy& policy) {
    validate_token_sampling_policy(policy);
    if (!token_sampling_enabled(policy)) return {std::max(1U, policy.top_k), 0.0F, 0.0};
    return {policy.top_k, policy.temperature, token_sampling_logit_cutoff(policy)};
}

namespace {

float reduce(float (&partial)[group]) {
    for (unsigned d = 16U; d; d >>= 1U)
        for (unsigned i = 0; i < d; ++i) partial[i] += partial[i + d];
    return partial[0];
}

template <Format F>
float native_dot(Shape shape, const std::uint8_t* row, const float* x) {
    float partial[group]{};
    if constexpr (F == Format::q8_0) {
        if (shape.order == Order::q8_prefetch8) {
            float leaves[8][group]{};
            for (unsigned k = 0; k < shape.width; ++k)
                leaves[k % 8U][k / 8U % group] += detail::decode<F>(row, k) * x[k];
            for (unsigned j = 0; j < 8U; ++j) partial[j] = reduce(leaves[j]);
            for (unsigned d = 4U; d; d >>= 1U)
                for (unsigned i = 0; i < d; ++i) partial[i] += partial[i + d];
            return partial[0];
        }
        if (shape.order == Order::q8_block) {
            for (unsigned b = 0; b < shape.width / group; ++b) {
                const auto* block = row + b * 34U;
                const float scale = weight::ieee_half::decode(weight::ggml_exact::load16(block));
                float sum = 0.0F;
                for (unsigned j = 0; j < group; ++j)
                    sum += static_cast<float>(std::bit_cast<std::int8_t>(block[j + 2U])) * x[b * group + j];
                partial[b % group] += sum * scale;
            }
            return reduce(partial);
        }
    }
    const unsigned chunk = shape.order == Order::dense16 ? 16U : 8U;
    for (unsigned k = 0; k < shape.width; k += chunk) {
        float& sum = partial[k / chunk % group];
        for (unsigned j = k; j < k + chunk; ++j) {
            const float w = detail::decode<F>(row, j);
            sum = shape.order == Order::dense8_fma ? std::fma(w, x[j], sum) : sum + w * x[j];
        }
    }
    return reduce(partial);
}

detail::Norms transform(std::span<const float> x, std::span<detail::Activation> groups) {
    float xx[group]{}, ee[group]{};
    for (unsigned g = 0; g < groups.size(); ++g) {
        auto& a = groups[g];
        float v[group];
        for (unsigned j = 0; j < group; ++j) {
            v[j] = x[g * group + j];
            xx[j] = std::fma(v[j], v[j], xx[j]);
        }
        fwht32(v);
        float mx = 0.0F;
        for (const float y : v) mx = std::max(mx, std::abs(y));
        a.scale = mx / 127.0F;
        for (unsigned j = 0; j < group; ++j) {
            const int q = mx == 0.0F ? 0 : static_cast<int>(std::nearbyint(v[j] / a.scale));
            const float d = std::fma(-static_cast<float>(q), a.scale, v[j]);
            ee[j] = std::fma(d, d, ee[j]);
            a.sum += q;
            for (unsigned b = 0; b < 8U; ++b) a.masks[b] |= ((static_cast<unsigned>(q) >> b) & 1U) << j;
        }
    }
    return {std::sqrt(reduce(xx)), std::sqrt(reduce(ee) / group)};
}

float estimate(const Plane& p, unsigned row, std::span<const detail::Activation> groups) {
    const auto t = locate(p.layout, row);
    float score = 0.0F;
    for (unsigned g = 0; g < groups.size(); ++g) {
        const auto& a = groups[g];
        int dot = 0;
        for (unsigned b = 0; b < t.bits; ++b) {
            const auto word = p.masks[t.masks + detail::mask_offset(t.rows, t.local, t.bits, g, b)];
            dot += (1 << b) * detail::sign_dot(word, a, [](unsigned mask) { return std::popcount(mask); });
        }
        score = std::fma(static_cast<float>(dot), a.scale * p.scale(row, g), score);
    }
    return score;
}

float output(float score, float cap) { return cap == 0.0F ? score : sh::softcap_g(score, cap); }

struct Ranked { float value; unsigned id; };
bool before(Ranked a, Ranked b) { return head_argmax::ordered_better(a.value, a.id, b.value, b.id); }

}  // namespace

float native_logit(const Plan& plan, unsigned token, std::span<const float> x) {
    const Shape s = plan.shape;
    if (token >= s.rows || x.size() != s.width) throw std::invalid_argument("invalid native head row");
    return dispatch(s.format, [&]<Format F>() {
        return output(native_dot<F>(s, plan.native.data() + token * s.row_bytes, x.data()), s.softcap);
    });
}

TokenDistribution Result::distribution() const {
    return make_token_distribution(logits, ids, policy);
}

Result evaluate(const Plan& plan, std::span<const float> x, const TokenSamplingPolicy& policy, Trace* trace) {
    const auto s = plan.shape;
    if (x.size() != s.width) throw std::invalid_argument("tiered head activation width");
    const auto f = filter(policy);
    if (trace) *trace = {};
    Result result;
    result.policy = policy;
    auto& receipt = result.receipt;
    receipt.reason = plan.bypass;
    std::vector<Ranked> exact;
    const auto score = [&](unsigned id) {
        const float y = native_logit(plan, id, x);
        if (std::isfinite(y)) {
            receipt.pick = head_argmax::merge(receipt.pick, {y, id, 0U});
            exact.push_back({y, id});
        } else {
            ++receipt.pick.nonfinite;
            if (f.temperature > 0.0F) throw std::invalid_argument("sampling requires finite logits");
        }
    };
    const Plane& p = plan.plane;
    if (p.usable() && std::all_of(x.begin(), x.end(), detail::admitted)) {
        const unsigned m = p.layout.shortlist;
        std::vector<detail::Activation> groups(p.layout.groups());
        const auto norms = transform(x, groups);
        std::vector<Ranked> ranked(s.rows);
        std::vector<Estimate> estimates(s.rows);
        for (unsigned row = 0; row < s.rows; ++row) {
            const float y = estimate(p, row, groups);
            const float high = std::nextafter(y + detail::margin(p.radii[row], norms),
                                              std::numeric_limits<float>::infinity());
            const unsigned id = p.token(row);
            ranked[row] = {y, id};
            estimates[id] = {y, output(high, s.softcap)};
        }
        std::partial_sort(ranked.begin(), ranked.begin() + m, ranked.end(), before);
        for (unsigned i = m; i < s.rows; ++i)
            receipt.omitted_upper = std::max(receipt.omitted_upper, estimates[ranked[i].id].upper);
        if (trace) trace->estimates = std::move(estimates);
        for (unsigned i = 0; i < m; ++i) {
            if (trace) trace->shortlist.push_back(ranked[i].id);
            score(ranked[i].id);
        }
        receipt.refined = m;
        std::sort(exact.begin(), exact.end(), before);
        const float kth = f.top_k && f.top_k <= exact.size() ? exact[f.top_k - 1U].value : head_argmax::kMissingScore;
        receipt.reason = receipt.pick.nonfinite ? Reason::overlap :
            detail::decide(f, receipt.omitted_upper, receipt.pick.value, kth, m, s.rows);
    } else if (p.usable()) {
        receipt.reason = Reason::activation_guard;
    }
    if (!receipt.certified()) {
        exact.clear();
        receipt.pick = {};
        exact.reserve(s.rows);
        for (unsigned id = 0; id < s.rows; ++id) score(id);
    }
    receipt.count = receipt.certified() ? receipt.refined : s.rows;
    if (f.temperature == 0.0F) {
        const auto take = std::min<std::size_t>(f.top_k, exact.size());
        std::partial_sort(exact.begin(), exact.begin() + static_cast<std::ptrdiff_t>(take), exact.end(), before);
        exact.resize(take);
    }
    result.ids.reserve(exact.size());
    result.logits.reserve(exact.size());
    for (const auto& entry : exact) {
        result.ids.push_back(entry.id);
        result.logits.push_back(entry.value);
    }
    return result;
}

std::vector<Result> evaluate_rows(const Plan& plan, std::span<const float> x, unsigned lanes, unsigned stride,
                                  const TokenSamplingPolicy& policy, Stats* stats) {
    if (!lanes || lanes > max_lanes || stride < plan.shape.width ||
        x.size() < std::size_t{lanes - 1U} * stride + plan.shape.width)
        throw std::invalid_argument("tiered head activation lanes or stride");
    std::vector<Result> results;
    results.reserve(lanes);
    for (unsigned l = 0; l < lanes; ++l) {
        results.push_back(evaluate(plan, x.subspan(std::size_t{l} * stride, plan.shape.width), policy));
        if (stats) stats->record(results.back().receipt);
    }
    return results;
}

}  // namespace strix::core::tiered_head
