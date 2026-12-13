// strix-kv-form-matrix-tests: the KV form registry (strix/session/kv_form_matrix.hpp) and the shared row codec
// (strix/attn/kv_row_forms.hpp) for every engine x backend:
//   - the table lists each engine/backend once, geometries are valid, every non-device cell says why;
//   - drift guard: the table's --kv capability equals each engine's own kKvCaps (supported mask, native);
//   - round trip: every bound form on every engine geometry decodes within the form's bound, BF16 tails bit for bit;
//   - read == reference: one decode attention row over the decoded cache stays within the propagated bound of the
//     FP64 attention over the BF16 rows;
//   - EXACT unchanged: no request resolves to native on every engine, every lossy request under exact is refused;
//   - --kv binding: bind_main strips the option, refuses a contract-only form with the table note, keeps native.
#include "strix/session/kv_form_matrix.hpp"
#include "strix/serve/resident_kv_format.hpp"
#include "strix/session/kv_row_append.hpp"
#include "strix/serve/paged_attention_metadata.hpp"
#include "strix/serve/resident_kv.hpp"
#include "strix/serve/resident_lane_pool.hpp"
#include "strix/model_data/inkling2_mini.hpp"

#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/ernie/pair_session.hpp"
#include "strix/profiles/ds41_rtx.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/profiles/qwen.hpp"
#include "strix/profiles/qwen_cuda.hpp"
#include "strix/profiles/qwen_dense_cuda.hpp"
#include "strix/profiles/qwen_dense_hip.hpp"
#include "glm/load/glm_rank_defaults.hpp"
#include "minimax/engine/mm_defaults.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
namespace kf = strix::session::kv_forms;
namespace kvp = strix::session::kv_precision;
namespace rf = strix::attn::kv_row_forms;
namespace cs = strix::attn::cache_shadow;

int failures = 0;
int checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::uint16_t bf16_bits(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffU + ((u >> 16U) & 1U);
    return std::uint16_t(u >> 16U);
}

std::string label(const kf::Row& r) {
    return std::string(kf::engine_name(r.engine)) + "/" + std::string(kf::backend_name(r.backend));
}

void table_shape() {
    for (std::uint8_t e = 0; e <= std::uint8_t(kf::Engine::gemma); ++e)
        for (std::uint8_t b = 0; b <= std::uint8_t(kf::Backend::cuda); ++b) {
            const auto n = std::count_if(kf::kRows.begin(), kf::kRows.end(), [&](const kf::Row& r) {
                return r.engine == kf::Engine(e) && r.backend == kf::Backend(b);
            });
            check(n == 1, "engine " + std::to_string(e) + " backend " + std::to_string(b) + " listed once");
        }
    for (const auto& r : kf::kRows) {
        check(r.geometry.valid(), label(r) + " geometry valid");
        for (std::size_t i = 0; i < kf::kForms.size(); ++i) {
            const auto& c = r.cells[i];
            if (c.state != kf::State::device) check(!c.note.empty(), label(r) + " non-device cell has a reason");
            if (c.state == kf::State::device) check((c.surfaces & (kf::write | kf::decode)) == (kf::write | kf::decode),
                                                    label(r) + " device cell writes and decodes");
            if (c.gate != kf::Gate::none) check(c.state == kf::State::device, label(r) + " gate verdict only on a device form");
        }
        // tier defaults name a gated form (or native / the engine's own model-defined form)
        for (const auto def : {r.fast_default, r.turbo_default}) {
            const auto i = kf::form_index(def);
            if (i < kf::kForms.size()) {
                const auto g = r.cells[i].gate;
                check(g == kf::Gate::fast_turbo || (def == r.turbo_default && g == kf::Gate::turbo),
                      label(r) + " tier default " + std::string(kvp::word(def)) + " holds a gate receipt");
            }
        }
    }
    // gate_admits: FAST takes fast+turbo only, TURBO also takes turbo; none / fail admit no tier.
    using strix::profile::Name;
    for (const auto tier : {Name::standard, Name::fast, Name::turbo}) {
        check(!kf::gate_admits(kf::Gate::none, tier) && !kf::gate_admits(kf::Gate::fail, tier),
              "gate none/fail admit nothing");
        check(kf::gate_admits(kf::Gate::fast_turbo, tier), "gate fast+turbo admits every tier word");
        check(kf::gate_admits(kf::Gate::turbo, tier) == (tier == Name::turbo), "gate turbo admits TURBO only");
    }
    // Inkling HIP NVFP4 K/V is TURBO-gated: the FAST wide preset must not name it (mini_serve_preset_kv_word).
    const auto& ink = kf::row(kf::Engine::inkling, kf::Backend::hip).cell(kvp::Precision::nvfp4);
    check(!kf::gate_admits(ink.gate, Name::fast) && kf::gate_admits(ink.gate, Name::turbo),
          "inkling HIP nvfp4 TURBO only");
}

void drift_guard() {
    const auto same = [](kf::Engine e, kf::Backend b, const kvp::Caps& caps) {
        const auto& r = kf::row(e, b);
        check(kf::device_mask(r) == caps.supported, label(r) + " table mask == kKvCaps.supported");
        check(r.native == caps.native, label(r) + " table native == kKvCaps.native");
        check(r.caps_engine == caps.engine, label(r) + " table engine name == kKvCaps.engine");
    };
    same(kf::Engine::qwen27, kf::Backend::hip, strix::qwen35::hip_profile::kKvCaps);
    same(kf::Engine::qwen27, kf::Backend::cuda, strix::qwen35::profile::kKvCaps);
    same(kf::Engine::qwen_flash, kf::Backend::hip, strix::qwen::profile::kKvCaps);
    same(kf::Engine::qwen_flash, kf::Backend::cuda, strix::qwen::cuda_profile::kKvCaps);
    same(kf::Engine::ds41, kf::Backend::hip, strix::deepseek41::pair_defaults::kKvCaps);
    same(kf::Engine::ds41, kf::Backend::cuda, strix::ds41::rtx::profile::kKvCaps);
    same(kf::Engine::glm, kf::Backend::hip, strix::glm::rank_defaults::kKvCaps);
    same(kf::Engine::minimax, kf::Backend::hip, strix::minimax::defaults::kKvCaps);
    // gemma4 declares its caps inline in src/gemma4/engine/profile.cpp: fp32 native, fp16 | int8.
    check(kf::device_mask(kf::row(kf::Engine::nemotron, kf::Backend::hip)) ==
              (kvp::bit(kvp::Precision::fp16) | kvp::bit(kvp::Precision::int8)),
          "gemma4 table mask == fp16|int8");
}

// Random BF16 row with a few outliers (the case that stresses group scales).
std::vector<std::uint16_t> random_row(std::mt19937& gen, std::uint32_t width) {
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<std::uint16_t> row(width);
    for (std::uint32_t i = 0; i < width; ++i) {
        float x = n(gen);
        if (i % 97U == 13U) x *= 24.0F;
        row[i] = bf16_bits(x);
    }
    return row;
}

struct Encoded {
    rf::Form form;
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales, tail;
    rf::PlaneRow view() { return {codes.data(), scales.data(), tail.data()}; }
};

Encoded encode(rf::Form form, const rf::Geometry& g, const std::vector<std::uint16_t>& row, unsigned& flags) {
    Encoded e{form, std::vector<std::uint8_t>(cs::code_bytes(form, g.span())), std::vector<std::uint16_t>(g.span() / cs::group),
              std::vector<std::uint16_t>(std::max(1U, g.bf16_tail))};
    flags |= rf::encode_plane(form, g, row.data(), e.view());
    return e;
}

// Round trip of one plane: every feature within bound(form, group amax), the BF16 tail bit for bit. Returns the
// largest per-feature bound (for the attention propagation).
std::vector<double> round_trip(const std::string& what, rf::Form form, const rf::Geometry& g, const std::vector<std::uint16_t>& row,
                               Encoded& e, std::vector<float>& decoded) {
    std::vector<double> bounds(g.width, 0.0);
    decoded.assign(g.width, 0.0F);
    const auto view = e.view();
    for (std::uint32_t i = 0; i < g.width; ++i) {
        const float x = cs::bf16_value(row[i]);
        const float y = rf::plane_value(form, g, view, i);
        decoded[i] = y;
        if (i >= g.span()) {
            check(bf16_bits(y) == row[i], what + " tail bit-exact");
            continue;
        }
        double amax = 0.0;
        const std::uint32_t g0 = i / cs::group * cs::group;
        for (std::uint32_t j = g0; j < g0 + cs::group; ++j) amax = std::max(amax, double(std::fabs(cs::bf16_value(row[j]))));
        bounds[i] = rf::bound(form, amax);
        if (std::fabs(double(x) - double(y)) > bounds[i] + 1e-30) {
            check(false, what + " feature " + std::to_string(i) + " within bound");
            return bounds;
        }
    }
    return bounds;
}

// Softmax attention of one query (dim features) over n rows: FP64.
std::vector<double> attend(const std::vector<double>& q, const std::vector<std::vector<double>>& k,
                           const std::vector<std::vector<double>>& v) {
    const double scale = 1.0 / std::sqrt(double(q.size()));
    std::vector<double> s(k.size());
    double m = -1e300;
    for (std::size_t r = 0; r < k.size(); ++r) {
        double dot = 0.0;
        for (std::size_t i = 0; i < q.size(); ++i) dot += q[i] * k[r][i];
        s[r] = dot * scale;
        m = std::max(m, s[r]);
    }
    double z = 0.0;
    for (auto& x : s) z += (x = std::exp(x - m));
    std::vector<double> o(v[0].size(), 0.0);
    for (std::size_t r = 0; r < k.size(); ++r)
        for (std::size_t i = 0; i < o.size(); ++i) o[i] += s[r] / z * v[r][i];
    return o;
}

void codec_and_read() {
    std::mt19937 gen(20261130U);
    for (const auto& r : kf::kRows) {
        if (r.backend != kf::Backend::hip && r.engine != kf::Engine::qwen27) continue;  // geometry is backend-independent
        const auto& g = r.geometry;
        for (std::size_t fi = 0; fi < kf::kForms.size(); ++fi) {
            const auto& cell = r.cells[fi];
            if (cell.state == kf::State::not_applicable || cell.state == kf::State::no_engine) continue;
            const rf::Form form = kf::row_form(kf::kForms[fi]);
            const std::string what = label(r) + " " + std::string(kvp::word(kf::kForms[fi]));
            check(rf::position_bytes(form, g) < rf::position_bytes(rf::Form::none, g), what + " saves bytes vs BF16");
            if (g.store == rf::Store::latent && form == rf::Form::k8v4)
                check(rf::position_bytes(form, g) == rf::position_bytes(rf::Form::kv8, g), what + " k8v4 latent == int8 latent");
            // One attention row: n positions, decode query per KV head (heads) or one latent query.
            constexpr std::uint32_t n = 48;
            const std::uint32_t heads = g.store == rf::Store::heads ? g.width / g.head_dim : 1U;
            const std::uint32_t kdim = g.store == rf::Store::heads ? g.head_dim : g.width;
            const std::uint32_t vdim = g.store == rf::Store::heads ? g.head_dim : g.span();
            std::vector<std::vector<std::vector<double>>> k_ref(heads), v_ref(heads), k_q(heads), v_q(heads);
            std::vector<double> k_err(heads, 0.0), v_err(heads, 0.0), v_max(heads, 0.0);
            std::vector<std::vector<double>> q(heads, std::vector<double>(kdim));
            std::normal_distribution<double> nd(0.0, 1.0);
            for (auto& qh : q)
                for (auto& x : qh) x = nd(gen);
            unsigned flags = 0U;
            for (std::uint32_t p = 0; p < n; ++p) {
                for (std::uint32_t plane = 0; plane < g.planes(); ++plane) {
                    const auto row = random_row(gen, g.width);
                    const rf::Form pf = rf::plane_form(form, g.store, plane != 0U);
                    auto enc = encode(pf, g, row, flags);
                    std::vector<float> dec;
                    const auto bounds = round_trip(what + (plane ? " V" : " K"), pf, g, row, enc, dec);
                    for (std::uint32_t h = 0; h < heads; ++h) {
                        const std::uint32_t base = g.store == rf::Store::heads ? h * g.head_dim : 0U;
                        const bool as_key = plane == 0U;
                        const bool as_value = g.store == rf::Store::latent || plane == 1U;
                        if (as_key) {
                            std::vector<double> kr(kdim), kq(kdim);
                            double e = 0.0;
                            for (std::uint32_t i = 0; i < kdim; ++i) {
                                kr[i] = cs::bf16_value(row[base + i]);
                                kq[i] = dec[base + i];
                                e += std::fabs(q[h][i]) * bounds[base + i];
                            }
                            k_ref[h].push_back(kr);
                            k_q[h].push_back(kq);
                            k_err[h] = std::max(k_err[h], e / std::sqrt(double(kdim)));
                        }
                        if (as_value) {
                            std::vector<double> vr(vdim), vq(vdim);
                            for (std::uint32_t i = 0; i < vdim; ++i) {
                                vr[i] = cs::bf16_value(row[base + i]);
                                vq[i] = dec[base + i];
                                v_err[h] = std::max(v_err[h], bounds[base + i]);
                                v_max[h] = std::max(v_max[h], std::fabs(vq[i]));
                            }
                            v_ref[h].push_back(vr);
                            v_q[h].push_back(vq);
                        }
                    }
                }
            }
            check(flags == 0U, what + " no encode flags on finite rows");
            for (std::uint32_t h = 0; h < heads; ++h) {
                const auto o_ref = attend(q[h], k_ref[h], v_ref[h]);
                const auto o_q = attend(q[h], k_q[h], v_q[h]);
                // |w - w'| <= (e^{2 dS} - 1) w; |o - o'| <= (e^{2 dS} - 1) max|v'| + max e_v
                const double limit = (std::exp(2.0 * k_err[h]) - 1.0) * v_max[h] + v_err[h] + 1e-9;
                double worst = 0.0;
                for (std::size_t i = 0; i < o_ref.size(); ++i) worst = std::max(worst, std::fabs(o_ref[i] - o_q[i]));
                check(worst <= limit, what + " head " + std::to_string(h) + " read == reference within bound (" +
                                          std::to_string(worst) + " > " + std::to_string(limit) + ")");
            }
        }
    }
}

void exact_unchanged() {
    for (const auto& r : kf::kRows) {
        const auto res = kf::resolve(r.engine, r.backend, strix::profile::Name::standard, kvp::Request{});
        check(res.precision == r.native && !res.changes_output(), label(r) + " exact keeps native KV");
        for (const auto p : kf::kForms) {
            kvp::Request req;
            kvp::set(req, kvp::word(p));
            bool refused = false;
            try {
                (void)kf::resolve(r.engine, r.backend, strix::profile::Name::standard, req);
            } catch (const kvp::RequestError&) {
                refused = true;
            }
            check(refused, label(r) + " exact refuses --kv " + std::string(kvp::word(p)));
        }
    }
    // Tier defaults through the table: Qwen 27B HIP FAST int8 / TURBO int4 (gate receipts), others native.
    const auto q27 = [](strix::profile::Name t) { return kf::resolve(kf::Engine::qwen27, kf::Backend::hip, t, kvp::Request{}).precision; };
    check(q27(strix::profile::Name::fast) == kvp::Precision::int8, "qwen27 hip fast default int8");
    check(q27(strix::profile::Name::turbo) == kvp::Precision::int4, "qwen27 hip turbo default int4");
    check(kf::resolve(kf::Engine::hy4, kf::Backend::hip, strix::profile::Name::turbo, kvp::Request{}).precision == kvp::Precision::bf16,
          "hy4 turbo keeps native (no receipt)");
}

void bind_main_flag() {
    {
        std::vector<std::string> args{"strix-hy4-rank", "--profile", "turbo", "--kv", "int4", "--model", "x"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        int argc = int(argv.size());
        bool refused = false;
        try {
            (void)kf::bind_main(argc, argv.data(), kf::Engine::hy4, kf::Backend::hip);
        } catch (const kvp::RequestError& e) {
            refused = std::string(e.what()).find("contract") != std::string::npos;
        }
        check(refused, "hy4 --kv int4 refused with the table state");
    }
    {
        std::vector<std::string> args{"--kv=bf16"};
        strix::ernie::pair::Settings settings;
        strix::ernie::pair::resolve_profile(args, settings, [](std::string_view) { return nullptr; });
        kvp::Request req;
        const auto unused = [] { return ""; };
        check(args.size() == 1U && kvp::take(args.front(), unused, req), "ernie accepts --kv=bf16");
        const auto res = kf::resolve(kf::Engine::ernie, kf::Backend::hip, settings.product.profile, req);
        check(res.source == kvp::Source::explicit_option && res.precision == kvp::Precision::bf16 &&
                  res.json().find("\"tier\":\"fast\"") != std::string::npos,
              "ernie receipt carries the resolved profile and explicit native form");
    }
    {
        kvp::Request req;
        kvp::set(req, "int4");
        bool refused = false;
        try {
            (void)kf::resolve(kf::Engine::ds41, kf::Backend::hip, strix::profile::Name::turbo, req);
        } catch (const kvp::RequestError& e) {
            refused = std::string(e.what()).find("model-defined") != std::string::npos;
        }
        check(refused, "ds41 --kv int4 refused as model-defined KV");
    }
}

void latent_layouts_and_gates() {
    using strix::profile::Name;
    for (const auto backend : {kf::Backend::hip, kf::Backend::cuda}) {
        const auto& ernie = kf::row(kf::Engine::ernie, backend);
        const auto& mla = ernie.geometry;
        const auto& hca = ernie.compressed_geometry;
        check(mla.valid() && mla.store == rf::Store::latent && mla.span() == 512U && mla.bf16_tail == 64U &&
              rf::position_bytes(rf::Form::kv8, mla) == 704U, "ERNIE MLA stores 512 latent features plus the BF16 rotary tail");
        check(hca.valid() && hca.store == rf::Store::latent && hca.span() == 448U && hca.bf16_tail == 64U &&
              rf::position_bytes(rf::Form::kv8, hca) == 632U, "ERNIE HCA stores its own compressed row geometry");
        check(kf::device_mask(ernie) == 0U, "ERNIE row geometries do not advertise compact device KV");
    }
    for (const auto engine : {kf::Engine::gemma, kf::Engine::nemotron}) {
        const auto& row = kf::row(engine, kf::Backend::hip);
        check(row.cell(kvp::Precision::int8).gate == kf::Gate::turbo, "global INT8 decode mirror holds a TURBO gate");
        check(kf::tier_default(row, Name::turbo) == kvp::Precision::fp32, "global INT8 mirror still needs a timed decode band");
    }
}


void inkling_fp8_policy() {
    using Name = strix::profile::Name;
    using strix::inkling2::resolve_mini_kv;
    kvp::Request fp8;
    kvp::set(fp8, "fp8");
    for (const auto tier : {Name::standard, Name::fast, Name::turbo}) {
        const auto defaults = resolve_mini_kv(tier, {}, "cuda");
        const bool turbo = tier == Name::turbo;
        const bool promoted = strix::model_data::inkling2_mini::kv::cuda_fp8_turbo_default;
        check(defaults.precision == (turbo && promoted ? kvp::Precision::fp8 : kvp::Precision::bf16),
              "Inkling CUDA tier selects the qualified default");
        if (turbo && !promoted) check(defaults.note.find("gate v2") != std::string::npos, "pending CUDA FP8 is visible");
        bool refused = false;
        try {
            const auto selected = resolve_mini_kv(tier, fp8, "cuda");
            check(selected.receipt().starts_with("kv=fp8 ") && selected.form == strix::attn::kv_grouped_rows::Fp8::identity,
                  "explicit CUDA form and receipt agree");
        } catch (const kvp::RequestError&) {
            refused = true;
        }
        check(refused == !turbo, "Inkling CUDA FP8 is explicit TURBO");
    }
    const auto hip = resolve_mini_kv(Name::turbo, {}, "hip");
    check(hip.precision == kvp::Precision::bf16 && hip.note.find("resident capacity gain") != std::string::npos,
          "Inkling HIP TURBO names the condition for selecting compact KV");
    const auto hy4 = kf::resolve(kf::Engine::hy4, kf::Backend::hip, Name::turbo, {});
    check(hy4.receipt().starts_with("kv=bf16 ") && hy4.note.find("fp8 unavailable") != std::string::npos,
          "Hy4 TURBO names the native fallback");
}

void grouped_fp8_layout() {
    using Layout = strix::attn::kv_grouped_rows::Fp8;
    constexpr strix::kv::Shape shape{8U, 128U};
    constexpr Layout layout{shape.kv_heads * shape.head_dim};
    constexpr auto plane = strix::kv::plane_layout(Layout::form, shape, 2U);
    static_assert(plane && layout.stride() == 1056U);
    std::vector<std::uint16_t> rows(2U * layout.width);
    for (std::size_t i = 0; i < rows.size(); ++i)
        rows[i] = bf16_bits(std::ldexp(static_cast<float>(static_cast<int>(i % 73U) - 36),
                                      static_cast<int>((i / Layout::group) % 13U) - 9));
    const std::uint32_t destinations[]{1U, 0U};
    std::vector<std::byte> packed(plane->bytes);
    check(strix::kv::row_codec::pack_rows(Layout::form, shape, 2U, packed, rows, destinations),
          "shared FP8 codec encodes two BF16 rows with permuted destinations");
    std::vector<std::uint8_t> interleaved(layout.stride() * 2U, 0xffU);
    for (unsigned row = 0; row < 2U; ++row) {
        auto* target = interleaved.data() + layout.offset(destinations[row]);
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(packed.data());
        for (unsigned h = 0; h < shape.kv_heads; ++h) {
            const auto physical = std::size_t{h} * 2U + destinations[row];
            const unsigned column = h * shape.head_dim;
            const unsigned groups = shape.head_dim / Layout::group;
            std::copy_n(bytes + physical * shape.head_dim, shape.head_dim, target + column);
            std::copy_n(bytes + plane->scale_offset + physical * groups, groups, target + layout.scale_offset(column));
        }
        bool equal = true;
        bool bounded = true;
        for (unsigned col = 0; col < layout.width; ++col) {
            const auto code = target[col];
            const auto scale = target[layout.scale_offset(col)];
            const auto value = Layout::decode(code, scale);
            const auto reference = std::ldexp(strix::weight::scalar_float::e4m3(code), static_cast<int>(scale) - 127);
            equal &= value == bf16_bits(reference);
            const float input = cs::bf16_value(rows[std::size_t{row} * layout.width + col]);
            const float error = std::abs(input - cs::bf16_value(value));
            bounded &= error <= std::abs(input) / 16.0F + std::ldexp(1.0F, static_cast<int>(scale) - 136);
        }
        check(equal, "prepared FP8 reader widens every group according to the codec reference");
        check(bounded, "token FP8 round trip meets the E4M3 rounding bound");
    }
}


struct TailTraits {
    using Visit = unsigned;
    static constexpr auto schedule() { return std::array{0U, 1U}; }
    static constexpr unsigned index(Visit visit) { return visit; }
    static constexpr bool valid(Visit visit) { return visit < 2U; }
    static constexpr auto layout(Visit visit, unsigned context, unsigned chunk) {
        return strix::session::make_visit_cache_layout<0>(context, chunk, 32U, visit == 0U ? 0U : 8U, {}, 0U);
    }
};

void mapped_host_tail() {
    namespace ss = strix::session;
    using Plan = ss::VisitCachePlan<TailTraits>;
    for (const auto form : {strix::kv::Form::bf16, strix::attn::kv_grouped_rows::Fp8::form}) {
        constexpr unsigned context = 20U;
        constexpr unsigned host_rows = 5U;
        const Plan local(context, 2U, form);
        const Plan split(context, 2U, form, host_rows);
        const auto row_words = split.visit(0U).kv_row_words();
        check(split.kv_bytes() == local.kv_bytes() && split.host_kv_bytes() == host_rows * row_words * 4U &&
              split.device_kv_bytes() + split.host_kv_bytes() == local.device_kv_bytes(),
              "host-tail placement conserves total bytes and moves only dense rows");
        check(split.visit(1U).placement.host == 0U && split.visit(1U).kv.ring == local.visit(1U).kv.ring &&
              split.kv_checkpoint_elements() == local.kv_checkpoint_elements(),
              "sliding ring and rollback scratch stay local");
        std::vector<std::uint16_t> keys(split.kv_elements_per_plane()), values(keys.size());
        std::vector<std::uint16_t> host_keys(split.host_kv_elements_per_plane()), host_values(host_keys.size());
        const ss::KvRowPlanes planes{keys, values, host_keys, host_values};
        const auto dense = ss::slice_kv_visit(split, 0U, planes);
        const auto ring = ss::slice_kv_visit(split, 1U, planes);
        check(dense.form == form && dense.device_slots == 15U && dense.slots == context &&
              dense.host_keys == host_keys.data() && dense.host_values == host_values.data(),
              "dense visit describes the mapped view");
        check(ring.keys == keys.data() + 15U * row_words && !ring.host_keys && !ring.host_values,
              "following ring uses the compact device offset");
        check(ss::kv_tail_local_row(14U, dense.device_slots) == 14U &&
              ss::kv_tail_local_row(15U, dense.device_slots) == 0U &&
              ss::kv_tail_local_row(19U, dense.device_slots) == 4U, "row address changes once across the cutoff");
        const auto incomplete = ss::slice_kv_visit(split, 0U, {keys, values, host_keys, {}});
        check(!incomplete.keys, "incomplete host plane refused");
    }
    bool refused = false;
    try {
        (void)Plan(20U, 2U, strix::kv::Form::bf16, 20U);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "host tail must admit a device prefix");
}

struct PagedTraits : TailTraits {
    static constexpr auto schedule() { return std::array{0U, 1U, 2U}; }
    static constexpr bool valid(Visit visit) { return visit < 3U; }
    static constexpr auto layout(Visit visit, unsigned context, unsigned chunk) {
        return strix::session::make_visit_cache_layout(context, chunk, 32U, visit == 1U ? 129U : 0U,
                                                       std::array{4U}, 2U);
    }
};

template <class T>
struct TestBuffer {
    explicit TestBuffer(std::size_t count) : data(count) {}
    auto span() { return std::span(data); }
    std::vector<T> data;
};

struct TestAppendBackend {
    template <class T> void copy(std::span<const T> input, std::span<T> output) {
        std::ranges::copy(input, output.begin());
    }
    void finish() {}
};

void mixed_prewarm_with_inactive_paged_slots() {
    namespace ss = strix::session;
    namespace serve = strix::serve;
    using Plan = ss::VisitCachePlan<PagedTraits>;
    using Slot = ss::ResidentRowSlot<Plan, TestBuffer>;
    const Plan plan(768U, 128U, strix::kv::Form::bf16, 0U, 32U);
    serve::ResidentLanePool<Slot> slots;
    slots.resize(4U);
    const auto upload = [](auto host, auto device) { std::ranges::copy(host, device.begin()); };
    for (unsigned slot = 0U; slot < 3U; ++slot)
        slots.ensure(slot, [&] { return std::make_unique<Slot>(plan, upload); });
    std::vector<unsigned> resets;
    const auto reset = [&](unsigned slot) {
        resets.push_back(slot);
        slots.at(slot)->reset([](std::span<float> history) { std::ranges::fill(history, 0.0F); });
    };
    reset(0U);  // Scalar/cohort prewarm leaves only slot zero active.
    resets.clear();
    bool threw = false;
    try { (void)slots.at(1U)->state(); }
    catch (const std::logic_error& error) { threw = std::string_view(error.what()) == "resident slot has no active state"; }
    check(threw, "the former mixed prewarm probe throws on a backed slot before its first reset");
    check(serve::prepare_mixed_prewarm_slots(slots, 2U, reset) == nullptr && resets == std::vector{1U} &&
          slots.at(0U)->state().committed() == 0U && slots.at(1U)->state().committed() == 0U &&
          slots.at(2U)->active_state() == nullptr, "the first mixed bucket initializes only the lanes it will use");

    const auto* unbacked = serve::prepare_mixed_prewarm_slots(slots, 4U, reset);
    check(unbacked && std::string_view(unbacked) == "slots-unbacked" && resets == std::vector{1U} &&
          slots.at(2U)->active_state() == nullptr, "an unbacked lane declines before initializing any lane");
    slots.at(1U)->state().poison();
    const auto* busy = serve::prepare_mixed_prewarm_slots(slots, 3U, reset);
    check(busy && std::string_view(busy) == "slots-busy" && resets == std::vector{1U} &&
          slots.at(1U)->state().poisoned() && slots.at(2U)->active_state() == nullptr,
          "a poisoned lane declines without changing any lane");
}

void paged_resident_slots() {
    namespace ss = strix::session;
    namespace grouped = strix::attn::kv_grouped_rows;
    using Form = strix::kv::Form;
    using Plan = ss::VisitCachePlan<PagedTraits>;
    using Slot = ss::ResidentRowSlot<Plan, TestBuffer>;
    for (const auto form : {Form::bf16, Form::e4m3_e8m0_g32, Form::int8_token, Form::int4_g16, Form::nvfp4_g16_row}) {
        const Plan plan(768U, 128U, form, 0U, 32U);
        const auto row_bytes = grouped::dispatch(form, []<Form F>() { return grouped::Row<F>{1U, 32U}.bytes(); },
                                                  std::size_t{0});
        check(row_bytes == plan.visit(0U).kv_row_words() * sizeof(std::uint16_t), "row codec and admission agree");
        check(plan.page_groups().size() == 2U && plan.page_entries() == 8U &&
              plan.device_kv_bytes() == plan.page_entries() * sizeof(std::uintptr_t) +
                  (2U * 768U + 256U) * row_bytes * 2U, "page geometry charges every visit and plane");

        unsigned uploads = 0U;  // publications (one per dirty range of a geometry)
        std::size_t uploaded = 0U;  // directory entries
        bool fail_upload = false;
        std::vector<std::uintptr_t> failed_snapshot;
        Slot slot(plan, [&](std::span<const std::uintptr_t> host, std::span<std::uintptr_t> device) {
            ++uploads;
            uploaded += host.size();
            check(!host.empty() && host.size() <= plan.page_entries() && host.size() == device.size(),
                  "a publication covers one dirty range of one geometry");
            std::ranges::copy(host, device.begin());
            if (fail_upload) {
                failed_snapshot.assign(host.begin(), host.end());
                throw std::runtime_error("injected paged publication failure");
            }
            if (!failed_snapshot.empty()) {
                check(std::ranges::equal(host, failed_snapshot), "publication retry reuses mapped pointers");
                failed_snapshot.clear();
            }
        });
        const auto reset = [&] { slot.reset([](std::span<float> h) { std::ranges::fill(h, 0.0F); }); };
        reset();
        auto& state = slot.state();
        check(slot.planes().keys.empty() && uploads == 0U, "empty paged slot has no payload");
        std::vector<float> history(plan.convolution_elements());
        std::vector<std::uint16_t> backup(plan.kv_checkpoint_elements());
        TestAppendBackend backend;
        const auto append = [&](unsigned first, unsigned count, bool staged) {
            auto& current = slot.state();
            current.append(backend, {first, count}, history, backup, [&] {
                for (const auto visit : Plan::visits()) {
                    auto rows = current.visit(visit);
                    for (unsigned pos = first; pos < first + count; ++pos) {
                        const unsigned index = rows.kv.wrapped ? pos % rows.kv.slots : pos;
                        for (const bool value : {false, true})
                            std::ranges::fill(std::span(rows.kv.pages.row(index, value, row_bytes), row_bytes),
                                static_cast<std::uint8_t>(pos / 2U + 2U * visit + static_cast<unsigned>(value)));
                    }
                }
            }, [] {}, nullptr, staged);
        };
        append(0U, 1U, false);
        append(1U, 127U, false);
        check(uploads == 2U && uploaded == 2U,
              "first append publishes one block per geometry and a same-page append does not publish");
        fail_upload = true;
        bool failed = false;
        try {
            append(128U, 128U, false);
        } catch (const std::runtime_error&) {
            failed = true;
        }
        check(failed && uploads == 3U && state.committed() == 128U, "failed publication keeps the frontier");
        fail_upload = false;
        append(128U, 128U, false);
        check(uploads == 5U && uploaded == 5U, "the failed range is republished and the boundary completes");

        const auto dense = state.visit(0U).kv;
        const auto ring = state.visit(1U).kv;
        const auto second = state.visit(2U).kv;
        check(dense.pages.blocks == second.pages.blocks && dense.pages.blocks != ring.pages.blocks &&
                  dense.pages.key_offset != second.pages.key_offset, "visits share only compatible block tables");
        const auto previous = *ring.pages.row(127U, true, row_bytes);
        append(256U, 128U, true);
        check(state.committed() == 256U && uploads == 6U && uploaded == 6U && *ring.pages.row(127U, true, row_bytes) != previous,
              "staged append grows dense pages but wraps the existing ring");
        state.commit_staged(backend, 0U, [](unsigned) {});
        check(state.committed() == 256U && *ring.pages.row(127U, true, row_bytes) == previous,
              "discard restores the overwritten committed ring row");
        std::size_t checkpoint_bytes = 0U;
        slot.visit_checkpoint_regions(state.committed(), [&](auto region) { checkpoint_bytes += region.size_bytes(); });
        check(checkpoint_bytes == 129U * 2U * row_bytes + plan.convolution_bytes(),
              "checkpoint contains live ring rows and histories across pages");
        reset();
        check(slot.state().committed() == 0U, "slot reset discards the frontier");
        append(0U, 1U, false);
        check(uploads == 8U && slot.state().committed() == 1U, "new generation publishes its own blocks");
        for (const auto& group : plan.page_groups()) {
            const auto directory = slot.planes().page_table + group.directory_offset;
            check(directory[0] != 0U && std::ranges::all_of(
                std::span(directory + 1U, group.blocks() - 1U), [](auto address) { return address == 0U; }),
                "republication clears unallocated entries of the previous generation");
        }
    }
}

void paged_decode_reservation() {
    namespace ss = strix::session;
    using Plan = ss::VisitCachePlan<PagedTraits>;
    using Slot = ss::ResidentRowSlot<Plan, TestBuffer>;
    for (const auto form : {strix::kv::Form::int8_token, strix::kv::Form::int4_g16}) {
        const Plan plan(768U, 128U, form, 0U, 32U);
        unsigned clones = 0U;
        Slot slot(plan, [](auto host, auto device) { std::ranges::copy(host, device.begin()); },
            [&](auto source, auto target) {
                ++clones;
                std::ranges::copy(source, target.begin());
            });
        slot.reset([](auto history) { std::ranges::fill(history, 0.0F); });
        auto& state = slot.state();
        using State = std::remove_reference_t<decltype(state)>;
        const std::array<typename State::AppendGroup, 1U> prefix{{{&state, {0U, 127U}}}};
        State::append_batch(prefix, [] {}, [] {}, [] {});
        const auto stride = plan.visit(0U).kv_row_words() * sizeof(std::uint16_t);
        const auto pages = state.visit(0U).kv.host_pages;
        auto* const shared_row = pages.row(126U, false, stride);
        *shared_row = 219U;
        const auto prefix_snapshot = slot.capture_pages(state.committed());
        slot.reserve_append_pages({127U, 2U});
        check(clones == 2U && state.committed() == 127U && !state.staged(),
              "reserving across a page boundary does not publish an append");
        auto* const private_row = pages.row(126U, false, stride);
        check(private_row != shared_row && *private_row == 219U && pages.row(128U, false, stride) != nullptr,
              "reservation detaches shared tails and maps the successor's writable page");
        *pages.row(127U, false, stride) = 97U;
        const std::array<typename State::AppendGroup, 1U> current{{{&state, {127U, 1U}}}};
        State::append_batch(current, [] {}, [] {}, [] {});
        check(state.committed() == 128U && *shared_row == 219U && !prefix_snapshot.empty(),
              "committing the current token leaves the reserved successor and shared prefix untouched");
    }
}

// The attention tile loaders (CUDA flash, HIP prepared paged) read compressed rows through read_piece. Its one-word
// path must give the same BF16 bits as the per-value Row::read for every code, scale and head, aligned or not.
void grouped_read_pieces() {
    namespace grouped = strix::attn::kv_grouped_rows;
    using Form = strix::kv::Form;
    struct U4 {
        std::uint32_t x, y, z, w;
    };
    std::mt19937 gen(20261201U);
    for (const auto form : {Form::e4m3_e8m0_g32, Form::int8_token, Form::int4_g16, Form::nvfp4_g16_row}) {
        grouped::dispatch(form, [&]<Form F>() {
            const grouped::Row<F> layout{8U, 128U};
            constexpr unsigned rows = 64U;
            std::vector<std::uint64_t> storage((layout.bytes() * rows + 7U) / 8U);
            auto* const base = reinterpret_cast<std::uint8_t*>(storage.data());
            for (std::size_t i = 0; i < layout.bytes() * rows; ++i) base[i] = static_cast<std::uint8_t>(gen() & 255U);
            std::uniform_int_distribution<int> exponent(-12, 12);
            std::uniform_real_distribution<float> magnitude(-4.0F, 4.0F);
            for (unsigned r = 0; r < rows; ++r) {
                auto* const row = base + r * layout.bytes();
                for (unsigned head = 0; head < layout.heads; ++head) {
                    if constexpr (F == Form::int8_token)
                        *reinterpret_cast<float*>(layout.scales(row, head)) = std::ldexp(magnitude(gen), exponent(gen));
                    if constexpr (F == Form::nvfp4_g16_row) *layout.outer(row, head) = std::ldexp(1.0F, exponent(gen));
                }
            }
            bool same = true;
            for (unsigned r = 0; r < rows; ++r) {
                const auto* const row = base + r * layout.bytes();
                for (unsigned head = 0; head < layout.heads; ++head) {
                    for (unsigned col = 0; col + 8U <= layout.dim; col += (r % 2U == 0U ? 8U : 3U)) {
                        const auto piece = grouped::read_piece<U4>(layout, row, head, col);
                        const std::uint32_t words[]{piece.x, piece.y, piece.z, piece.w};
                        for (unsigned i = 0; i < 8U; ++i)
                            same = same && static_cast<std::uint16_t>(words[i / 2U] >> (16U * (i % 2U))) ==
                                               layout.read(row, head, col + i);
                    }
                }
            }
            check(same, std::string("read_piece one-word decode equals Row::read bits for ") +
                            std::string(strix::kv::name(F)));
            return 0;
        }, 0);
    }
}

struct CompactPagedTraits : PagedTraits {
    static constexpr auto layout(Visit visit, unsigned context, unsigned chunk) {
        return strix::session::make_visit_cache_layout(context, chunk, 128U, visit == 1U ? 129U : 0U,
                                                       std::array{4U}, 2U);
    }
};

void compact_paged_nvfp4() {
    namespace ss = strix::session;
    namespace grouped = strix::attn::kv_grouped_rows;
    constexpr auto form = strix::kv::Form::nvfp4_g16_paged;
    constexpr auto block_rows = grouped::page_rows_for(form);
    using Plan = ss::VisitCachePlan<CompactPagedTraits>;
    using Slot = ss::ResidentRowSlot<Plan, TestBuffer>;
    const Plan plan(257U, 16U, form, 0U, 128U);
    constexpr grouped::Row<form> row{1U, 128U};
    static_assert(block_rows == 16U && row.bytes() == 72U);
    check(plan.page_groups()[0].blocks() == 17U && plan.page_groups()[0].block_bytes == 4U * block_rows * row.bytes(),
          "physical paging charges 72 bytes per head, token and plane");
    std::size_t uploaded = 0U;
    Slot slot(plan, [&](std::span<const std::uintptr_t> host, std::span<std::uintptr_t> device) {
        uploaded += host.size();
        std::ranges::copy(host, device.begin());
    });
    slot.reset([](std::span<float> h) { std::ranges::fill(h, 0.0F); });
    const auto planes = slot.planes();
    planes.ensure_pages(planes.page_owner, 0U, 16U);
    check(uploaded == 2U, "page 0 allocated for both geometries");
    planes.ensure_pages(planes.page_owner, 16U, 1U);
    check(uploaded == 4U, "position 16 allocates a new page in both geometries");

    auto& state = slot.state();
    const auto ordinary = state.visit(0U).kv;
    auto* before = ordinary.host_pages.row(15U, false, row.bytes());
    auto* after = ordinary.host_pages.row(16U, false, row.bytes());
    check(before != after && ordinary.host_pages.row(16U, true, row.bytes()) == after + 16U * row.bytes(),
          "cross-page addresses and K/V plane offsets");
    const auto [table, host] = state.paged_attention_table(0U);
    check(table && host[0] + 15U * row.bytes() == reinterpret_cast<std::uintptr_t>(before) &&
              host[1] == reinterpret_cast<std::uintptr_t>(after), "exact page and row address");
    row.codes(after, 0U)[0] = 0x97U;
    row.scales(after, 0U)[0] = 0x38U;
    std::uint16_t out[8]{};
    row.read8(after, 0U, 0U, out);
    check(out[0] == bf16_bits(6.0F) && out[1] == bf16_bits(-0.5F) &&
              out[1] == row.read(after, 0U, 1U), "reader decodes packed E2M1 and E4M3 directly");

    using State = std::remove_reference_t<decltype(state)>;
    struct Group {
        State* state;
        ss::KvAppendChunk chunk;
    };
    const std::array<Group, 1U> groups{{{&state, {15U, 2U}}}};
    strix::serve::PagedAttentionMetadata metadata;
    check(metadata.build(std::span<const Group>(groups), strix::serve::AttentionPhase::verify),
          "metadata accepts rows crossing a 16-token page");
    const auto lanes = metadata.lanes(0U);
    check(lanes.size() == 2U && lanes[0].write_row == 15U && lanes[0].write_page == host[0] &&
              lanes[1].write_row == 0U && lanes[1].write_page == host[1], "metadata binds the compact writes");
    unsigned regions = 0U;
    ss::visit_page_regions(ordinary.host_pages, 15U, 2U, false, row.bytes(), [&](auto bytes) {
        check(bytes.size() == row.bytes(), "checkpoint is split at the 16-token boundary");
        ++regions;
    });
    check(regions == 2U, "checkpoint visits both pages separately");
}

void paged_inkling_policy() {
    using strix::inkling2::resolve_mini_kv;
    using strix::profile::Name;
    using strix::inkling2::mini_kv_paged;
    using strix::kv::Form;
    using strix::serve::resident_draft_graph_kv_supported;
    check(resident_draft_graph_kv_supported(Form::bf16, false, false, true, false), "CUDA linear BF16 admits draft/verify");
    check(!resident_draft_graph_kv_supported(Form::int8_token, true, false, true, true),
          "CUDA quantized paged KV declines the chained draft/verify graph");
    check(!resident_draft_graph_kv_supported(Form::bf16, false, true, true, false),
          "mapped host KV declines the chained draft/verify graph");
    using strix::serve::resident_draft_graph_kv_admits;
    const bool chain_probe = strix::serve::cuda_paged_quantized_kv_probe();
    for (const Form form : {Form::e4m3_e8m0_g32, Form::nvfp4_g16_paged}) {
        check(resident_draft_graph_kv_admits(form, true, true, true, true) &&
              !resident_draft_graph_kv_admits(form, false, true, true, true) &&
              !resident_draft_graph_kv_admits(form, true, true, false, true) &&
              !resident_draft_graph_kv_admits(form, true, true, true, false),
              "CUDA compressed draft/verify requires a paged row-split probe");
        check(resident_draft_graph_kv_supported(form, true, false, true, true) ==
                  (chain_probe && strix::serve::resident_kv_windows_supported(form, true, false)) &&
              !resident_draft_graph_kv_supported(form, true, false, true, false) &&
              !resident_draft_graph_kv_supported(form, true, true, true, true),
              "CUDA compressed graph resolves the explicit probe and respects the host-tail veto");
    }
    check(!resident_draft_graph_kv_admits(Form::int8_token, true, true, true, true),
          "the CUDA probe does not re-admit the faulting INT8 graph");
    kvp::Request cuda_int8;
    kvp::set(cuda_int8, "int8");
    check(!mini_kv_paged("cuda", Name::fast, 0U, cuda_int8), "CUDA page-only forms still require the layout switch");
    for (const std::string_view backend : {"cuda", "hip"}) {
        const bool hip = backend == "hip";
        for (const auto tier : {Name::standard, Name::fast, Name::turbo}) {
            const bool pages = mini_kv_paged(backend, tier, 0U);
            check(!pages, "implicit KV starts with the linear layout");
            const auto selected = resolve_mini_kv(tier, {}, backend, pages);
            check(selected.precision == kvp::Precision::bf16 && selected.source == kvp::Source::native,
                  "ungauged tier uses native KV");
            const auto compact = strix::inkling2::mini_kv_capacity_candidate(backend, tier, {});
            const bool admits_compact = hip && (tier == Name::fast || tier == Name::turbo);
            check(compact.has_value() == admits_compact, "only qualified HIP tiers offer compact KV");
            if (compact)
                check(compact->paged && compact->precision.source == kvp::Source::capacity &&
                      compact->precision.precision == (tier == Name::fast ? kvp::Precision::int8 : kvp::Precision::int4) &&
                      compact->precision.form == strix::kv::name(strix::inkling2::mini_kv_form(compact->precision)),
                      "capacity candidate binds the gated tier's paged form");
            for (const std::string_view off : {"bf16", "native"}) {
                kvp::Request request;
                kvp::set(request, off);
                const bool off_pages = mini_kv_paged(backend, tier, 0U, request);
                check(!off_pages, "the OFF switch keeps the linear cache");
                check(resolve_mini_kv(tier, request, backend, off_pages).precision == kvp::Precision::bf16,
                      "the OFF switch reads BF16");
                check(!strix::inkling2::mini_kv_capacity_candidate(backend, tier, request),
                      "explicit BF16 and native override resident capacity policy");
            }
            if (hip && tier != Name::standard) {
                kvp::Request int4;
                kvp::set(int4, "int4");
                check(mini_kv_paged(backend, tier, 0U, int4), "an explicit page-only form selects pages");
            }
        }
        for (const auto format : {kvp::Precision::fp8, kvp::Precision::int8, kvp::Precision::int4, kvp::Precision::nvfp4}) {
            kvp::Request explicit_form;
            kvp::set(explicit_form, kvp::word(format));
            for (const auto tier : {Name::standard, Name::fast, Name::turbo}) {
                bool accepted = false;
                try {
                    const auto selected = resolve_mini_kv(tier, explicit_form, backend, true);
                    accepted = selected.precision == format && selected.changes_output();
                    if (format == kvp::Precision::nvfp4) {
                        using strix::kv::Form;
                        const bool enabled = strix::envcfg::flag("STRIX_SERVE_KV_NVFP4_COMPACT", false,
                                                                 strix::EnvFlagMatch::exact);
                        const auto expected = enabled ? Form::nvfp4_g16_paged : Form::nvfp4_g16_row;
                        check(strix::inkling2::mini_kv_form(selected) == expected &&
                                  selected.form == strix::kv::name(expected),
                              "CLI and serve bind the resolved NVFP4 form");
                        check(strix::serve::resident_kv_layout_name(selected, true) ==
                                  (enabled ? "paged16" : "paged128"), "KV page width is reported");
                        check((selected.identity() != "kv=nvfp4") == enabled, "compact KV identity is distinct");
                    }
                } catch (const kvp::RequestError&) {}
                check(accepted == (tier != Name::standard),
                      "paged KV precision only widens the non-exact tiers on both devices");
            }
        }
    }
    kvp::Request int8;
    kvp::set(int8, "int8");
    bool refused_quality = false;
    try {
        (void)resolve_mini_kv(Name::quality, int8, "hip", true);
    } catch (const kvp::RequestError& error) {
        refused_quality = std::string_view(error.what()).find("requires --profile fast or --profile turbo") != std::string_view::npos;
    }
    check(refused_quality, "HIP paged INT8 requires FAST or TURBO");
    kvp::Request int4;
    kvp::set(int4, "int4");
    bool refused = false;
    try {
        (void)resolve_mini_kv(Name::turbo, int4, "cuda");
    } catch (const kvp::RequestError& error) {
        refused = std::string_view(error.what()).find("STRIX_INK_KV_PAGED") != std::string_view::npos;
    }
    check(refused, "linear layout refuses a page-only form with the activation switch");
}

void resident_kv_regimes() {
    using strix::profile::Name;
    using strix::serve::ResidentKvMode;
    using strix::serve::load_resident_kv_regime;
    const auto compact = strix::inkling2::mini_kv_capacity_candidate("hip", Name::fast, {});
    check(!kf::capacity_candidate(kf::Engine::inkling, kf::Backend::hip, Name::fast, {}, false),
          "page-off disables the automatic compact candidate");
    struct Admission {
        std::shared_ptr<unsigned> allocation;
        std::uint32_t slots;
    };
    const auto test = [&](unsigned target, unsigned context, unsigned native_slots, unsigned compact_slots,
                          bool native_oom, bool compact_oom, unsigned load_count, bool expect_compact) {
        ResidentKvMode effective{strix::inkling2::resolve_mini_kv(Name::fast, {}, "hip"), false};
        unsigned loads = 0;
        std::weak_ptr<unsigned> previous;
        auto result = load_resident_kv_regime(effective, compact, target, context,
            [&](const ResidentKvMode& mode, bool probe) -> Admission {
                ++loads;
                check(previous.expired(), "the preceding format releases its memory before a probe");
                if ((mode.paged ? compact_oom : native_oom) && probe)
                    throw strix::DeviceAllocationError("fixture", 1);
                const unsigned slots = mode.paged ? compact_slots : native_slots;
                auto allocation = std::make_shared<unsigned>(loads);
                previous = allocation;
                return {std::move(allocation), slots};
            });
        check(loads == load_count && result.allocation && *result.allocation == loads,
              "returned service owns the final allocation");
        check(effective.paged == expect_compact && result.slots == (expect_compact ? compact_slots : native_slots),
              "native fits or compact increases the admitted slot count");
        check(effective.precision.json().find("requested_slots=" + std::to_string(target)) != std::string::npos &&
              effective.precision.json().find("context=" + std::to_string(context)) != std::string::npos,
              "receipt explains the requested regime");
    };
    test(1U, 4096U, 1U, 1U, false, false, 1U, false);
    test(64U, 4096U, 64U, 64U, false, false, 1U, false);
    test(64U, 131072U, 20U, 39U, false, false, 2U, true);
    test(20U, 131072U, 20U, 20U, false, false, 1U, false);
    test(64U, 131072U, 20U, 20U, false, false, 3U, false);
    test(64U, 131072U, 20U, 0U, false, true, 3U, false);
    test(64U, 131072U, 0U, 39U, true, false, 2U, true);
    ResidentKvMode effective{strix::inkling2::resolve_mini_kv(Name::fast, {}, "hip"), false};
    bool reported_native_error = false;
    try {
        (void)load_resident_kv_regime(effective, compact, 64U, 131072U,
            [](const ResidentKvMode& mode, bool) -> Admission {
                throw strix::DeviceAllocationError(mode.paged ? "compact allocation" : "native allocation", 1);
            });
    } catch (const strix::DeviceAllocationError& error) {
        reported_native_error = std::string_view(error.what()) == "native allocation";
    }
    check(reported_native_error, "both OOM arms preserve the original allocation error");
}

// RTX ticket i30-e3_kvgate faulted (illegal address, nvlddmkm 153) on CUDA int8 paged128 KV: context 4096, 512-row
// rounds, a 2074-row prompt, 300 tokens and 8-row verify windows with one lookahead round. The host geometry of that
// run (writer row bytes, plan stride, scale placement, page directory) is replayed here and stays in bounds, and the
// CUDA runtime declines the form at startup until a device memcheck receipt localises the fault.
void cuda_paged_quantized_decline() {
    namespace ss = strix::session;
    namespace grouped = strix::attn::kv_grouped_rows;
    using Form = strix::kv::Form;
    using strix::serve::ResidentKvDecline;
    using strix::serve::admit_resident_kv_form;
    using strix::serve::resident_kv_backend_decline;
    for (const auto form : {Form::e4m3_e8m0_g32, Form::int8_token, Form::int4_g16, Form::nvfp4_g16_row,
                            Form::nvfp4_g16_paged}) {
        check(resident_kv_backend_decline(form, true, true, false) == ResidentKvDecline::cuda_paged_quantized,
              "CUDA paged quantised KV is declined");
        check(resident_kv_backend_decline(form, true, true, true) == ResidentKvDecline::none,
              "the probe switch admits CUDA paged quantised KV for its qualification run");
        check(resident_kv_backend_decline(form, true, false, false) == ResidentKvDecline::none,
              "HIP paged quantised KV keeps its path");
        check(admit_resident_kv_form(form, true, false) == form, "HIP admission returns the form unchanged");
    }
    check(resident_kv_backend_decline(Form::bf16, true, true, false) == ResidentKvDecline::none &&
              resident_kv_backend_decline(Form::bf16, false, true, false) == ResidentKvDecline::none &&
              resident_kv_backend_decline(Form::e4m3_e8m0_g32, false, true, false) == ResidentKvDecline::none,
          "CUDA BF16 pages and every linear form are unchanged");
    check(admit_resident_kv_form(Form::bf16, true, true) == Form::bf16, "CUDA paged BF16 is admitted");
    if (!strix::serve::cuda_paged_quantized_kv_probe()) {
        bool declined = false;
        try {
            (void)admit_resident_kv_form(Form::int8_token, true, true);
        } catch (const std::invalid_argument&) {
            declined = true;
        }
        check(declined, "CUDA paged INT8 refuses at startup instead of faulting");
    }

    // Inkling head geometry: the writer's row equals the plan stride and every head's scales stay inside the row.
    namespace dims = strix::model_data::inkling2_mini::dims;
    constexpr auto heads = static_cast<unsigned>(dims::kv_heads);
    constexpr auto dim = static_cast<unsigned>(dims::head_dim);
    for (const auto form : {Form::e4m3_e8m0_g32, Form::int8_token, Form::int4_g16, Form::nvfp4_g16_row,
                            Form::nvfp4_g16_paged}) {
        const bool ok = grouped::dispatch(form, [&]<Form F>() {
            const grouped::Row<F> row{heads, dim};
            std::vector<std::uint8_t> bytes(row.bytes());
            auto* base = bytes.data();
            const auto last_scales = static_cast<std::size_t>(row.scales(base, heads - 1U) - base);
            const auto last_codes = static_cast<std::size_t>(row.codes(base, heads - 1U) - base);
            return row.bytes() == grouped::stride(F, heads * dim, dim) && row.bytes() % 16U == 0U &&
                   last_codes + row.codes_per_head() <= row.bytes() &&
                   last_scales + row.scales_per_head() <= row.bytes();
        }, false);
        check(ok, "Inkling row bytes match the plan stride and hold every head's scales");
    }

    // Page directory replay at the failing context, round rows and positions (prompt, decode, verify, lookahead).
    using Plan = ss::VisitCachePlan<PagedTraits>;
    const Plan plan(4096U, 512U, Form::int8_token, 0U, 32U);
    const auto groups = plan.page_groups();
    std::vector<std::uintptr_t> directory(plan.page_entries());
    std::uintptr_t next = std::uintptr_t{1} << 20U;
    for (const auto& group : groups)
        for (unsigned block = 0U; block < group.blocks(); ++block) {
            directory[group.directory_offset + block] = next;
            next += static_cast<std::uintptr_t>(group.block_bytes);
        }
    constexpr unsigned written = 2074U + 300U + 8U + 8U;
    for (const auto visit : Plan::visits()) {
        const auto& layout = plan.visit(visit);
        const auto& group = groups[layout.page_group];
        const auto stride = layout.kv_row_words() * sizeof(std::uint16_t);
        const auto key = static_cast<std::size_t>(layout.page_key_offset);
        const auto value = key + std::size_t{group.block_rows} * stride;
        const grouped::Pages pages{directory.data() + group.directory_offset, key, value, {}, group.block_rows};
        const unsigned ring = layout.kv.ring != 0U ? layout.kv_rows : 0U;
        bool inside = stride == grouped::Row<Form::int8_token>{1U, 32U}.bytes();
        for (unsigned position = 0U; position < written; ++position) {
            const auto page = grouped::physical_slot(position, ring) / group.block_rows;
            if (page >= group.blocks()) {
                inside = false;
                break;
            }
            const auto lo = directory[group.directory_offset + page];
            for (const bool plane : {false, true}) {
                const auto row = reinterpret_cast<std::uintptr_t>(grouped::Lane{pages, position}.write(ring, plane, stride));
                inside = inside && row >= lo && row + stride <= lo + group.block_bytes;
            }
        }
        check(inside, "i30-e3 page replay keeps every K/V row inside its page block");
    }
}

}  // namespace

// Writer variants: --kv nvfp4-recip / nvfp4-mae-v1 / fp8-e4m3 on Inkling CUDA only, FAST class (EXACT refuses); the CUDA
// paged16 default stays mae-v1 on every backend (mae-v2 is opt-in); unit-scale E4M3 rows encode / decode.
void form_variants() {
    using strix::profile::Name;
    namespace g = strix::attn::nvfp4_group;
    using Unit = strix::attn::kv_grouped_rows::Fp8Unit;
    const auto* v4 = kf::variant("nvfp4-recip");
    const auto* v8 = kf::variant("fp8-e4m3");
    const auto* v1 = kf::variant("nvfp4-mae-v1");
    check(v4 && v8 && v1 && !kf::variant("nvfp4"), "variant words are listed");
    check(v1 && v1->identity == "kv-nvfp4-g16-paged16-mae-v1", "the previous paged16 writer stays selectable");
    for (const auto& w : kvp::kVariantWords) {
        kvp::Request q;
        kvp::set(q, w.word);
        check(q.variant == w.word && q.value == w.precision && kf::variant(w.word), "--kv variant word parses");
    }
    check(v4 && v4->identity == "kv-nvfp4-g16-paged16-mae-v2" && v8 && v8->identity == "kv-fp8-e4m3-unit-v1",
          "variant identities");
    for (const auto tier : {Name::fast, Name::turbo}) {
        const auto r = kf::resolve_variant(kf::Engine::inkling, kf::Backend::cuda, tier, "nvfp4-recip", true);
        check(r.precision == kvp::Precision::nvfp4 && r.form == g::kRecipIdentity, "nvfp4-recip resolves");
        check(r.identity() == "kv=nvfp4@kv-nvfp4-g16-paged16-mae-v2", "nvfp4-recip identity is distinct");
        check(strix::serve::resident_nvfp4_form(r) == strix::kv::Form::nvfp4_g16_paged &&
                  strix::serve::resident_nvfp4_rule(r) == g::Rule::reciprocal_scale &&
                  strix::serve::resident_kv_layout_name(r, true) == "paged16", "nvfp4-recip binds the paged16 layout + rule");
        auto copy = r;
        strix::serve::resolve_resident_kv_layout(copy, true);
        check(copy.form == r.form, "the compact switch keeps the variant form");
        const auto old = kf::resolve_variant(kf::Engine::inkling, kf::Backend::cuda, tier, "nvfp4-mae-v1", true);
        auto old_copy = old;
        strix::serve::resolve_resident_kv_layout(old_copy, true, true);
        check(old_copy.form == "kv-nvfp4-g16-paged16-mae-v1" && strix::serve::resident_nvfp4_rule(old) == g::Rule::mae_v1 &&
                  strix::serve::resident_kv_layout_name(old, true) == "paged16" &&
                  old.identity() == "kv=nvfp4@kv-nvfp4-g16-paged16-mae-v1", "nvfp4-mae-v1 keeps the old writer");
        const auto f = kf::resolve_variant(kf::Engine::inkling, kf::Backend::cuda, tier, "fp8-e4m3", false);
        check(f.precision == kvp::Precision::fp8 && strix::serve::resident_fp8_unit(f) &&
                  f.identity() == "kv=fp8@kv-fp8-e4m3-unit-v1", "fp8-e4m3 resolves");
    }
    const auto refused = [](auto fn) {
        try { fn(); } catch (const kvp::RequestError&) { return true; }
        return false;
    };
    for (const auto tier : {Name::standard, Name::quality})
        check(refused([&] { (void)kf::resolve_variant(kf::Engine::inkling, kf::Backend::cuda, tier, "nvfp4-recip"); }) &&
                  refused([&] { (void)kf::resolve_variant(kf::Engine::inkling, kf::Backend::cuda, tier, "fp8-e4m3"); }),
              "EXACT / quality refuse the variants");
    check(refused([] { (void)kf::resolve_variant(kf::Engine::inkling, kf::Backend::hip, Name::fast, "nvfp4-recip"); }) &&
              refused([] { (void)kf::resolve_variant(kf::Engine::qwen27, kf::Backend::cuda, Name::fast, "fp8-e4m3"); }) &&
              refused([] { (void)kf::resolve_variant(kf::Engine::inkling, kf::Backend::cuda, Name::fast, "nvfp4-recip", false); }) &&
              refused([] { (void)kf::resolve_variant(kf::Engine::inkling, kf::Backend::cuda, Name::fast, "fp4"); }) &&
              refused([] { (void)kf::resolve_variant(kf::Engine::inkling, kf::Backend::cuda, Name::fast, "fp8-e4m3", true); }),
          "variants are refused off their row, without pages, with pages when linear-only, or unknown");
    check(strix::kv::effective_writer(strix::kv::Form::bf16, strix::kv::Writer::nvfp4_recip) == strix::kv::Writer::standard &&
              strix::kv::effective_writer(strix::kv::Form::nvfp4_g16_paged, strix::kv::Writer::nvfp4_recip) ==
                  strix::kv::Writer::nvfp4_recip &&
              strix::kv::effective_writer(strix::kv::Form::e4m3_e8m0_g32, strix::kv::Writer::fp8_unit) ==
                  strix::kv::Writer::fp8_unit, "a writer variant applies to its own form only");
    // Plain nvfp4: the table resolution names no paged writer; the paged16 binding picks the backend default
    // (mae-v1 on both backends until the mae-v2 gate rows pass).
    kvp::Request plain;
    kvp::set(plain, "nvfp4");
    const auto d = kf::resolve(kf::Engine::inkling, kf::Backend::cuda, Name::fast, plain, true);
    check(strix::serve::resident_nvfp4_rule(d) == g::Rule::mae_v1 && d.form != g::kRecipIdentity, "table form unchanged");
    check(strix::serve::paged_nvfp4_default_form(true) == "kv-nvfp4-g16-paged16-mae-v1" &&
              strix::serve::paged_nvfp4_default_form(false) == "kv-nvfp4-g16-paged16-mae-v1", "paged16 default stays mae-v1");
    // The process writer binds once; a second, different binding is refused.
    check(strix::kv::bind_process_writer(strix::kv::Writer::nvfp4_recip) &&
              strix::kv::bind_process_writer(strix::kv::Writer::nvfp4_recip) &&
              !strix::kv::bind_process_writer(strix::kv::Writer::standard) &&
              strix::kv::process_writer() == strix::kv::Writer::nvfp4_recip, "process writer binds once");
    // Unit-scale E4M3: every finite code round-trips, satfinite clamp, NaN code, RNE to the nearest code.
    bool round = true;
    for (unsigned c = 0; c < 256U; ++c) {
        if ((c & 0x7FU) == 0x7FU) continue;
        const float x = strix::weight::scalar_float::e4m3(static_cast<std::uint8_t>(c));
        round = round && Unit::encode(x) == c &&
                Unit::decode(static_cast<std::uint8_t>(c), 0x55U) == strix::weight::scalar_float::bf16_encode(x);
    }
    check(round, "E4M3 unit codes round-trip (scale byte ignored)");
    check(Unit::encode(1.0e6F) == 0x7EU && Unit::encode(-1.0e6F) == 0xFEU && Unit::encode(464.0F) == 0x7EU &&
              (Unit::encode(std::nanf("")) & 0x7FU) == 0x7FU, "satfinite clamp to 448 and NaN code");
    std::mt19937 rng(77U);
    std::uniform_real_distribution<float> u(-500.0F, 500.0F);
    bool nearest = true;
    for (int i = 0; i < 20000; ++i) {
        const float x = u(rng) * (i % 3 == 0 ? 0.001F : 1.0F);
        const float got = std::fabs(strix::weight::scalar_float::e4m3(Unit::encode(x)) - x);
        for (unsigned c = 0; c < 0x7FU; ++c) {
            const float y = strix::weight::scalar_float::e4m3(static_cast<std::uint8_t>(c | (x < 0.0F ? 0x80U : 0U)));
            nearest = nearest && (std::fabs(x) > 448.0F || got <= std::fabs(y - x));
        }
    }
    check(nearest, "unit E4M3 encode picks a nearest code");
    check(Unit{128}.stride() == 128U && Unit{100}.stride() == 112U && Unit{128}.offset(3) == 384U, "unit row stride");
}

int main() {
    table_shape();
    drift_guard();
    codec_and_read();
    exact_unchanged();
    bind_main_flag();
    latent_layouts_and_gates();
    inkling_fp8_policy();
    grouped_fp8_layout();
    mapped_host_tail();
    mixed_prewarm_with_inactive_paged_slots();
    paged_resident_slots();
    paged_decode_reservation();
    grouped_read_pieces();
    paged_inkling_policy();
    resident_kv_regimes();
    compact_paged_nvfp4();
    cuda_paged_quantized_decline();
    form_variants();
    if (failures != 0) {
        std::fprintf(stderr, "strix-kv-form-matrix-tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("strix-kv-form-matrix-tests: PASS (%d checks)\n", checks);
    return 0;
}
