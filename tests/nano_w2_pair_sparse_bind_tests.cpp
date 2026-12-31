#include <strix/core/moe_wave32_gemv.cuh>
#include <strix/models/nemochonk/nano_w2_pair_sparse_bind.hpp>
#include <strix/weight/formats/ieee_half.hpp>
#include <bit>
#include <random>
#include <map>

namespace nano = strix::nemochonk::nano_w2_pair_sparse;
namespace moe = strix::moe;

static_assert(nano::memory_budget_bytes(1) == 855638016ULL);
static_assert(nano::memory_budget_bytes() == 23957864448ULL);
static_assert(nano::top_k == 10);
#if defined(__CUDACC__) && !defined(__HIPCC__)
static_assert(moe::w2_pair_detail::batch_loads);
static_assert(nano::routed_slots(2, 20, false));
static_assert(!nano::routed_slots(2, 19, false));
static_assert(!nano::routed_slots(2, 21, false));
static_assert(!nano::routed_slots(3, 30, false));
#else
static_assert(!nano::routed_slots(2, 20, false));
#endif
static_assert(nano::compact_decode(1, 10, 512, 768));
static_assert(!nano::compact_decode(2, 10, 512, 768));
static_assert(!nano::compact_decode(1, 9, 512, 768));
static_assert(!nano::compact_decode(1, 10, 256, 768));
static_assert(!nano::compact_decode(1, 10, 512, 512));
using Route = nano::ReplacementRoute;
static_assert(Route{1, 1, true, false, false, false, false}.eligible());
static_assert(!Route{2, 1, true, false, false, false, false}.eligible());
static_assert(!Route{1, 2, true, false, false, false, false}.eligible());
static_assert(!Route{1, 1, false, false, false, false, false}.eligible());
static_assert(!Route{1, 1, true, true, false, false, false}.eligible());
static_assert(!Route{1, 1, true, false, true, false, false}.eligible());
static_assert(!Route{1, 1, true, false, false, true, false}.eligible());
static_assert(!Route{1, 1, true, false, false, false, true}.eligible());

// NVCC checks the CUDA contract above at compile time. The CPU reference
// below calls helpers that are device-only in a CUDA translation unit.
#if !defined(__CUDACC__)
static void check(bool ok) {
    if (!ok) throw std::runtime_error("Nano W2 binding mismatch");
}

namespace fixture {
struct Buffer { std::size_t n; };
struct Info { std::vector<unsigned> dims; };
struct Tensor { Info* info; unsigned dtype; Buffer* dev; bool pair_planes; };
bool pair_down_shape(const Tensor& w, unsigned experts) {
    return w.dtype == 1 && w.info->dims == std::vector<unsigned>{4096, 768, experts};
}
struct Store { std::map<std::string, Tensor> map; };
struct Draft {
    bool loaded = true;
    unsigned layer_idx = 40;
    struct { unsigned top_k = 10, experts = 512, latent = 768; } cfg;
    Store store;
};
struct Graph { bool captured = false; };
struct Runner {
    Draft* mtp_drafter;
    Store store;
    bool q8_fast_capable = true;
    Graph mtp_ar_graph, mtp_graphs[6], mtp_copy_graphs[6][6];
    struct {
        unsigned cap = 6;
        Buffer *moe_ids, *d_uniq_eid, *d_uniq_mask, *moe_act, *moe_slots, *hip_x16_tmp;
    } pf;
};

void test_wide() {
    constexpr Route ar{8, 1, true, false, false, false, false};
    constexpr Route verify{8, 1, true, false, false, true, false};
    constexpr Route copy{1, 1, true, false, false, true, false};
    static_assert(nano::wide_target_rows(ar, false, false, 0, false, false, false) == 8);
    static_assert(nano::wide_target_rows(verify, false, false, 1, true, false, true) == 16);
    static_assert(nano::wide_target_rows(copy, false, false, 1, true, true, true) == 16);
    static_assert(!nano::wide_target_rows(copy, false, false, 1, true, true, false));
    static_assert(!nano::wide_target_rows(verify, true, false, 1, true, false, true));
    static_assert(!nano::wide_target_rows(verify, false, true, 1, true, false, true));
    static_assert(!nano::wide_target_rows(verify, false, false, 1, false, false, true));
    static_assert(!nano::wide_target_rows(verify, false, false, 2, true, false, true));
    for (unsigned c = 1; c <= 9; ++c) {
        const bool admitted = nano::distinct_batch(true, true, c, c);
        check(admitted == (c >= 2 && c <= 8));
        check(!nano::distinct_batch(false, true, c, c));
        check(!nano::distinct_batch(true, false, c, c));
        check(!nano::distinct_batch(true, true, c, c - 1));
        const Route batch{c, 1, admitted, false, false, false, false};
        check(nano::wide_target_rows(batch, false, false, 0, false, false, true) == (admitted ? c : 0U));
        for (unsigned active = 1; admitted && active <= c; ++active) {
            check(nano::verify_shape(active, 10, 512, 768, false, c));
            check(nano::routed_slots(active, active * 10, true, true));
        }
    }
    auto invalid = ar;
    invalid.concurrency = 9;
    check(!nano::wide_target_rows(invalid, false, false, 0, false, false, true));
    for (unsigned rows = 1; rows <= 17; ++rows) {
        check(nano::verify_shape(rows, 10, 512, 768, true, 16) == (rows <= 16));
        check(nano::routed_slots(rows, rows * 10, true, true) == (rows <= 16));
        check(!nano::routed_slots(rows, rows * 10 - 1, true, true));
    }
    Buffer ids{160}, masks{640}, count{1}, act{160*4096}, slots{160*768};
    struct {
        unsigned cap;
        Buffer *moe_ids, *d_uniq_eid, *d_uniq_mask, *d_uniq_count, *moe_act, *moe_slots;
    } pf{16, &ids, &ids, &masks, &count, &act, &slots};
    check(nano::wide_capacity(pf, 16));
    for (auto* buf : {&ids, &masks, &count, &act, &slots}) {
        --buf->n;
        check(!nano::wide_capacity(pf, 16));
        ++buf->n;
    }
}

void test_mtp(bool requested) {
    using Mtp = nano::MtpReplacementRoute;
    constexpr Route base{1, 1, true, false, false, true, false};
    Mtp route{base, 5, 40, true, true, false, false, true, true};
    for (unsigned k = 0; k <= 8; ++k) {
        route.depth = k;
        const bool valid = k >= 1 && k <= 5;
        check(route.eligible() == valid);
        const unsigned n = (k + 1) * 10, masks = k >= 4 ? 2 * n : n;
        check(Mtp::capacity(k, k + 1, n, n, masks) == valid);
        check(!Mtp::capacity(k, k, n, n, masks));
        check(!Mtp::capacity(k, k + 1, n - 1, n, masks));
        check(!Mtp::capacity(k, k + 1, n, n - 1, masks));
        check(!Mtp::capacity(k, k + 1, n, n, masks - 1));
        check(nano::verify_shape(k + 1, 10, 512, 768, true) == (k <= 7));
        check(nano::verify_shape(k + 1, 10, 512, 768, false) == (k == 0));
        check(nano::routed_slots(k + 1, n, true) == (k <= 7));
        check(!nano::routed_slots(k + 1, n - 1, true));
        check(nano::routed_slots(k + 1, n, false) == (k == 0));
    }
    route.depth = 5;
    for (bool* field : {&route.opt_in, &route.internal, &route.external, &route.copy15,
                        &route.wave32, &route.draft_ready, &route.route.soa, &route.route.serving}) {
        *field = !*field;
        check(!route.eligible());
        *field = !*field;
    }
    route.route.concurrency = 2;
    check(!route.eligible());

    struct Source {
        const std::uint8_t* dev;
        struct Plane { const std::uint8_t* p; } *pair_planes;
        const std::uint8_t* original_down() const {
            if (!dev) throw std::logic_error("B17 unavailable");
            return dev;
        }
    };
    const std::uint8_t original = 0, packed = 1;
    Source::Plane plane{&packed};
    Source source{&original, &plane};
    check(nano::down_source(source, true) == &original);
    source.dev = nullptr;
    check(nano::down_source(source, true) == &packed);
    try {
        (void)nano::down_source(source, false);
        check(false);
    } catch (const std::logic_error&) {}

    Buffer layer{nano::memory_budget_bytes(1)}, ids{60}, masks{120}, act{60*4096},
           slots{60*768}, tmp{60*4096*17/32};
    Info up{{768,4096,512}}, down{{4096,768,512}};
    Draft d;
    Runner r{};
    r.mtp_drafter = &d;
    r.pf = {6, &ids, &ids, &masks, &act, &slots, &tmp};
    d.store.map["blk.40.ffn_up_exps.weight"] = {&up, 1, &layer, false};
    check(!nano::draft_ready(d));
    auto& w = d.store.map["blk.40.ffn_down_exps.weight"];
    w = {&down, 1, &layer, false};
    check(nano::draft_ready(d));
    check(nano::admit_mtp(r, base, 5, false, false) == requested);
    check(!nano::admit_mtp(r, base, 5, false, true));
    check(nano::draft_for_rotation(r, 5, false, true) == &d.store);
    auto refused = [&] {
        try { (void)nano::draft_for_rotation(r, 5, false, true); }
        catch (const std::logic_error&) { return true; }
        return false;
    };
    for (bool* flag : {&r.mtp_ar_graph.captured, &r.mtp_graphs[5].captured,
                       &r.mtp_copy_graphs[4][3].captured, &w.pair_planes}) {
        *flag = true;
        check(refused());
        *flag = false;
    }
    --tmp.n;
    check(refused());
    check(nano::draft_for_rotation(r, 5, false, false) == &d.store);
    d.layer_idx = 0;
    check(!nano::draft_ready(d));
    d.layer_idx = 40;
    --layer.n;
    check(!nano::draft_ready(d));
}
} // namespace fixture

template<unsigned M>
static void compare(nano::LayerView p, const std::uint8_t* src, unsigned dead) {
    float x[M * nano::D] = {};
    std::mt19937 rng(67 + dead);
    unsigned masks[nano::blocks]{};
    for (unsigned b = 0; b < nano::blocks; ++b) {
        for (unsigned m = 0; m < M; ++m) {
            for (unsigned j = dead; j < 16; ++j) {
                const auto i = m*nano::D + b*32 + (j+b)%16;
                if ((j+m)%3 != 1) x[i] = float(1+rng()%1000)/113.f;
                if ((j+m)%3 != 0) x[i+16] = -float(1+rng()%1000)/997.f;
            }
        }
        masks[b] = moe::w2_pair_mask<M>(x+b*32, nano::D);
        check(unsigned(std::popcount(masks[b])) == 16-dead);
    }
    for (unsigned r = 0; r < nano::H; ++r) {
        float sum[M]{}, ref[M]{};
        for (unsigned b = 0; b < nano::blocks; ++b) {
            const auto* a = x+b*32;
            const auto* codes = p.codes + b*16*nano::H+r;
            const auto e = p.exponents[b*nano::H+r];
            if (masks[b] == 0xffffU)
                moe::w2_pair_detail::block<M,true>(codes,nano::H,e,a,nano::D,masks[b],sum);
            else if (masks[b])
                moe::w2_pair_detail::block<M,false>(codes,nano::H,e,a,nano::D,masks[b],sum);

            // Dense B17 dot32 visits four lows then four highs per word.
            const auto* w = src + (r*nano::blocks+b)*17;
            for (unsigned m = 0; m < M; ++m) {
                float dot = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    const unsigned j = i/8*4+i%4, half = i/4%2;
                    const auto n = std::uint8_t((w[1+j] >> (4*half)) & 15);
                    dot = std::fma(moe::e2m1_nibble_to_fp32(n), a[m*nano::D+j+16*half], dot);
                }
                const volatile float scaled = dot * moe::e8m0_to_fp32(*w);
                ref[m] += scaled;
            }
        }
        for (unsigned m = 0; m < M; ++m)
            check(std::bit_cast<unsigned>(sum[m]) == std::bit_cast<unsigned>(ref[m]));
    }
}

// Host model of the two interleaved half2 accumulators in the dense CUDA reference.
static float rounded_half(float v) {
    std::uint16_t h{};
    check(strix::weight::ieee_half::encode_finite(v, h));
    return strix::weight::ieee_half::decode(h);
}

static float dot_ih2(const std::uint8_t* src, const float* x) {
    float acc[2][2]{};
    for (unsigned j = 0; j < 16; ++j)
        for (unsigned h = 0; h < 2; ++h) {
            const auto code = std::uint8_t((src[1+j] >> (4*h)) & 15U);
            auto& v = acc[j%2][h];
            v = rounded_half(std::fma(moe::e2m1_nibble_to_fp32(code), x[j+16*h], v));
        }
    return (rounded_half(acc[0][0]+acc[1][0]) + rounded_half(acc[0][1]+acc[1][1])) *
           moe::e8m0_to_fp32(src[0]);
}

// Emulate the two device broadcasts and arithmetic policies on the same
// four-row load and scalar visitation path used by the routed kernels.
template<bool Half>
struct FourRows {
    const float* x;
    float sums[4][2][2]{};
    unsigned visited{};

    void add(unsigned t, unsigned codes) {
        check(x[t] != 0.f && !(visited & (1U << t)));
        visited |= 1U << t;
        for (unsigned i = 0; i < 4; ++i) {
            const auto code = std::uint8_t((codes >> (8*i)) & 15U);
            auto& v = sums[i][Half ? t%2 : 0][Half ? t/16 : 0];
            v = std::fma(moe::e2m1_nibble_to_fp32(code), x[t], v);
            if constexpr (Half) v = rounded_half(v);
        }
    }

    float result(unsigned i) const {
        const auto& a = sums[i];
        if constexpr (Half)
            return rounded_half(a[0][0]+a[1][0]) + rounded_half(a[0][1]+a[1][1]);
        else return a[0][0];
    }
};

static void check_grouped(const std::uint8_t* planes, std::size_t count) {
    namespace detail = moe::w2_pair_detail;
    static_assert(!detail::admits_pairs(1) && detail::admits_pairs(2));
    static_assert(detail::admits_pairs(160) && !detail::admits_pairs(161));
    for (unsigned n : {0U, 1U, 2U, 3U, 40U, 64U, 80U, 128U, 160U}) {
        for (unsigned distinct = 1; distinct <= 161; ++distinct) {
            unsigned ids[160]{}, mates[160]{};
            std::uint64_t masks[161][4]{};
            for (unsigned j = 0; j < n; ++j) {
                ids[j] = j % distinct;
                masks[ids[j]][j / 64] |= 1ULL << (j % 64);
                mates[j] = 999;
            }
            const unsigned words = n <= 64 ? 1U : n <= 128 ? 2U : 4U;
            for (unsigned u = distinct; u; --u)
                detail::emit_pair_mates(masks[u - 1], words, n, mates);
            for (unsigned j = 0; j < n; ++j)
                check(mates[j] == detail::pair_mate(ids, n, j));
        }
    }
    for (unsigned distinct : {1U, 54U, 65U, 80U}) {
        unsigned ids[80]{}, writes[80]{}, groups = 0;
        for (unsigned j = 0; j < 80; ++j) ids[j] = j % distinct;
        for (unsigned j = 0; j < 80; ++j) {
            const unsigned mate = detail::pair_mate(ids, 80, j);
            if (mate == j) continue;
            ++groups;
            ++writes[j];
            if (mate == 80) continue;
            check(mate > j && mate < 80 && ids[mate] == ids[j]);
            ++writes[mate];
        }
        check(groups == (distinct == 1 ? 40 : distinct));
        for (auto n : writes) check(n == 1);
    }

    // Compare every partial bit before the unchanged XOR tree. Include
    // disjoint halves of the same byte, overlapping masks and empty blocks.
    float ref[2][4][32]{}, got[2][4][32]{};
    for (unsigned b = 0; b < nano::H/32; ++b) {
        const unsigned masks[] = {b%3 ? 0x8000000fU : 0U, b%5 ? 0x400f0001U : 0U};
        float x[2][32]{};
        for (unsigned j = 0; j < 2; ++j)
            for (unsigned t = 0; t < 32; ++t)
                if (masks[j] & (1U << t)) x[j][t] = float(b+t+1)/(j ? -73.f : 19.f);
        const auto idx = (nano::H/32+b)*nano::D;
        const auto* row = planes + idx*16;
        FourRows<false> dots[] = {{x[0]}, {x[1]}};
        detail::PairDots<FourRows<false>> pair{dots[0], dots[1], masks[0], masks[1]};
        detail::visit_four<false>(row, nano::D, masks[0] | masks[1], pair);
        for (unsigned j = 0; j < 2; ++j) {
            check(dots[j].visited == masks[j]);
            if (!masks[j]) continue;
            FourRows<false> single{x[j]};
            detail::visit_four<false>(row, nano::D, masks[j], single);
            for (unsigned i = 0; i < 4; ++i) {
                const float scale = moe::e8m0_to_fp32(planes[count*16+idx+i]);
                ref[j][i][b%32] += single.result(i)*scale;
                got[j][i][b%32] += dots[j].result(i)*scale;
                check(std::bit_cast<unsigned>(ref[j][i][b%32]) ==
                      std::bit_cast<unsigned>(got[j][i][b%32]));
            }
        }
    }
}

// Exercise the GGUF down orientation, including the final block of expert 1.
static void check_routed(const std::vector<std::uint8_t>& raw) {
    constexpr auto blocks = nano::H / 32;
    constexpr auto count = 2 * nano::D * blocks;
    static_assert(nano::single_row(1, 10));
    static_assert(!nano::single_row(8, 80) && !nano::single_row(8, 10));
    std::vector<std::uint8_t> planes(raw.size());
    for (unsigned i = 0; i < count; ++i)
        moe::w2_pair_detail::pack_block(raw.data(), planes.data(), count, blocks, nano::D, i);

    namespace detail = moe::w2_pair_detail;
    check_grouped(planes.data(), count);
    check(detail::aligned_tile(planes.data(), planes.data()+count*16, nano::D));
    check(!detail::aligned_tile(planes.data()+1, planes.data(), nano::D));
    check(!detail::aligned_tile(planes.data(), planes.data()+1, nano::D));
    check(!detail::aligned_tile(planes.data(), planes.data(), 96));
    static_assert(nano::D / detail::tile_rows * nano::top_k * detail::waves == 960);

    // Five vectors give exactly 10,240 pairs, including an integral 70% dead.
    for (unsigned dead : {0U, 25U, 50U, 70U, 100U}) {
        for (unsigned sample = 0; sample < 5; ++sample) {
            float x[nano::H]{};
            unsigned votes[blocks]{};
            for (unsigned b = 0; b < blocks; ++b) {
                for (unsigned j = 0; j < 16; ++j) {
                    const unsigned k = (sample * blocks + b) * 16 + j;
                    if ((k * 37) % 20 < dead / 5) {
                        x[b*32+j] = -0.f;
                        continue;
                    }
                    if (k % 3 != 1) x[b*32+j] = float(k+1)/113.f;
                    if (k % 3 != 0) x[b*32+j+16] = -float(k+1)/997.f;
                }
                for (unsigned t = 0; t < 32; ++t)
                    if (x[b*32+t] != 0.f) votes[b] |= 1U << t;
            }
            const auto compare_rows = [&]<unsigned lanes>(auto dot) {
                for (unsigned r = 0; r < nano::D; r += 4) {
                    float ref[4][lanes]{}, got[4][lanes]{};
                    for (unsigned b = 0; b < blocks; ++b) {
                        const auto* src = raw.data() + ((nano::D+r)*blocks+b)*17;
                        for (unsigned i = 0; i < 4; ++i)
                            ref[i][b%lanes] += dot(src+i*blocks*17, x+b*32);
                        if (!votes[b]) continue;
                        const auto idx = (blocks+b)*nano::D+r;
                        const auto scales = detail::load_four(planes.data()+count*16+idx);
                        const auto* row = planes.data() + (blocks+b)*16*nano::D+r;
                        FourRows<lanes == 16> sparse{x+b*32};
                        detail::visit_four<lanes == 16>(row, nano::D, votes[b], sparse);
                        check(sparse.visited == votes[b]);
                        for (unsigned i = 0; i < 4; ++i)
                            got[i][b%lanes] += sparse.result(i) *
                                moe::e8m0_to_fp32(std::uint8_t(scales >> (8*i)));
                    }
                    for (unsigned i = 0; i < 4; ++i) {
                        for (unsigned step = lanes/2; step; step /= 2)
                            for (unsigned j = 0; j < step; ++j) {
                                ref[i][j] += ref[i][j+step];
                                got[i][j] += got[i][j+step];
                            }
                        check(std::bit_cast<unsigned>(got[i][0]) == std::bit_cast<unsigned>(ref[i][0]));
                    }
                }
            };
            compare_rows.template operator()<32>(strix::core::moe_wave32::b17_dot32);
            for (auto& v : x) v = rounded_half(v);
            compare_rows.template operator()<16>(dot_ih2);
        }
    }
}

int main(int argc, char** argv) {
    const bool mtp = argc > 1 && std::string_view(argv[1]) == "mtp";
    const bool wide = argc > 1 && std::string_view(argv[1]) == "wide";
    fixture::test_wide();
    check(nano::wide_requested() == wide);
    fixture::test_mtp(argc == 1 || mtp);
    if (argc > 1 && !mtp && !wide) {
        check(!nano::enabled());
        const auto empty = nano::pack_layer_w2_pair_sparse({});
        check(empty.codes.empty() && empty.exponents.empty());
        return 0;
    }
    check(nano::enabled());
    std::vector<std::uint8_t> raw(nano::memory_budget_bytes(1,2));
    std::mt19937 rng(58);
    for (std::size_t i = 0; i < raw.size(); ++i)
        raw[i] = std::uint8_t(i%17 ? rng() : 115+rng()%25);
    try {
        (void)nano::pack_layer_w2_pair_sparse(raw);
        return 1;
    } catch (const std::invalid_argument&) {}
    check_routed(raw);
    const auto layer = nano::pack_layer_w2_pair_sparse(raw,2);
    check(layer.codes.size() == 2*nano::code_bytes);
    check(layer.exponents.size() == 2*nano::exponent_bytes);
    const nano::LayerView view{layer.codes.data(), layer.exponents.data(), 2};
    check(!view.expert(2).codes);
    for (unsigned dead : {0U,4U,8U,12U,16U}) {
        const auto p = view.expert(1);
        const auto* src = raw.data()+nano::expert_bytes;
        compare<1>(p,src,dead);
        compare<4>(p,src,dead);
        compare<8>(p,src,dead);
    }
}
#endif
