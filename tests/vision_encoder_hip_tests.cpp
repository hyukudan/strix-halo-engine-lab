// Device self-test of the shared vision encoder: synthetic towers on the HIP runner against the host FP32 reference.
// Gate (per row of the hidden state and of every tap): cosine mean >= 0.9995, min >= 0.998, relative L2 <= 2 %.
// Needs a GPU; run it before any family adapter's ticket. Exit 0 = PASS. Every line carries the FNV-1a of the device
// output bytes. `--bench OFF_REFERENCE` checks tail linears against a separate OFF capture and adds a forward of a
// 32 x 1024 tower (SwiGLU 2816, 1,521 patches) with its time.
// Capture with both STRIX_F16_DENSE_TAIL=0 and STRIX_VISION_GEMM_EPILOGUE=0 using --bench-save-reference FILE.
// `--forms-gate`: every EncoderForms switch against the incumbent form on the same towers (the bit-keeping forms
// byte for byte, the other two under the reference gate) and per-head q/k norm against the host reference. A switch
// has no device receipt until this mode has passed on a node.
// --schedule-bytes GRID TERMS FILE captures a complete synthetic 27-block
// tower at the requested patch grid, using the current process switches.
#include "strix/vision/embed_cache.hpp"

#include "vision_encoder_toy.hpp"
#include "dense_fixture_checks.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

using namespace strix::vision;
using vision_toy::make_grid;
using vision_toy::make_tower;
using vision_toy::Tower;

namespace {

struct Score {
    double cos_mean = 0.0, cos_min = 1.0, rel_l2 = 0.0;
    bool pass() const { return cos_mean >= 0.9995 && cos_min >= 0.998 && rel_l2 <= 0.02; }
};
Score score(const std::vector<float>& got, const std::vector<float>& want, unsigned rows, unsigned width) {
    Score s;
    if (got.size() != want.size() || got.size() != std::size_t{rows} * width) return {0.0, 0.0, 1.0};
    double err = 0.0, ref = 0.0;
    for (unsigned r = 0; r < rows; ++r) {
        double ab = 0.0, aa = 0.0, bb = 0.0;
        for (unsigned k = 0; k < width; ++k) {
            const double a = static_cast<double>(got[std::size_t{r} * width + k]), b = static_cast<double>(want[std::size_t{r} * width + k]);
            ab += a * b;
            aa += a * a;
            bb += b * b;
            err += (a - b) * (a - b);
        }
        const double c = aa > 0.0 && bb > 0.0 ? ab / std::sqrt(aa * bb) : 0.0;
        s.cos_mean += c / rows;
        s.cos_min = std::min(s.cos_min, c);
        ref += bb;
    }
    s.rel_l2 = ref > 0.0 ? std::sqrt(err / ref) : 1.0;
    return s;
}

std::uint64_t fnv(const std::vector<float>& v, std::uint64_t h = 1469598103934665603ULL) {
    for (const float f : v) {
        std::uint32_t b;
        std::memcpy(&b, &f, 4);
        for (unsigned k = 0; k < 4U; ++k) h = (h ^ ((b >> (8U * k)) & 0xFFU)) * 1099511628211ULL;
    }
    return h;
}
unsigned long long hash_of(const EncoderOutput& o) {
    std::uint64_t h = fnv(o.hidden);
    for (const auto& t : o.taps) h = fnv(t, h);
    return h;
}

struct Case {
    const char* name;
    EncoderConfig cfg;
    unsigned gh, gw, tiles;
    bool split;
};

EncoderConfig tower(unsigned width, unsigned heads, unsigned mlp, EncoderConfig::Norm norm, EncoderConfig::Mlp act, EncoderConfig::Pos pos,
                    unsigned patch) {
    EncoderConfig c;
    c.layers = 3;
    c.width = width;
    c.heads = heads;
    c.mlp_width = mlp;
    c.norm = norm;
    c.mlp = act;
    c.pos = pos;
    c.pos_grid = c.has_learned() ? 6U : 0U;
    c.patch = patch;
    c.qkv_bias = c.out_bias = true;
    c.mlp_bias = act != EncoderConfig::Mlp::swiglu;
    return c;
}

bool run(const Case& k, std::uint64_t seed, unsigned attention_terms) {
    Tower t = make_tower(k.cfg, seed, 48);
    const PatchGrid g = make_grid(k.cfg, k.gh, k.gw, seed + 1U, k.tiles);
    const PositionInputs p = default_positions(k.cfg, t.w, g);
    const EncoderOutput want = reference_encode(k.cfg, t.w, g, p);
    EncoderOptions opt;
    opt.split_activations = k.split;
    opt.attention_terms = attention_terms;
    opt.mlp_workspace_bytes = std::size_t{1} << 20U;  // several MLP chunks
    Encoder enc(k.cfg, opt);
    std::printf("attention terms %u backend %s\n", attention_terms, enc.arithmetic());
    enc.load(t.w);
    EncodeStats stats;
    stats.per_layer = true;
    const EncoderOutput got = enc.encode(g, p, stats);
    const EncoderOutput twice = enc.encode(g, p);
    bool ok = got.hidden == twice.hidden && got.taps.size() == want.taps.size();  // deterministic, workspace reuse
    Score worst = score(got.hidden, want.hidden, g.rows, k.cfg.width);
    ok = ok && worst.pass();
    for (std::size_t i = 0; ok && i < want.taps.size(); ++i) {
        const Score s = score(got.taps[i], want.taps[i], g.rows, k.cfg.width);
        ok = s.pass();
        if (s.cos_min < worst.cos_min) worst = s;
    }
    // projector linear + cache path on the device backend
    vision_toy::ToyAdapter adapter(t);
    ReferenceEncoder ref(k.cfg, t.w);
    Digest d{};
    const CachedEncode dev = encode_cached(adapter, enc, t.w, nullptr, d, g), host = encode_cached(adapter, ref, t.w, nullptr, d, g);
    std::vector<float> a(dev.rows->bf16.size()), b(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = from_bf16(dev.rows->bf16[i]);
        b[i] = from_bf16(host.rows->bf16[i]);
    }
    const Score proj = score(a, b, g.rows, 48);
    ok = ok && proj.pass();
    const EncoderPlan pl = plan(k.cfg, g.rows, k.tiles, opt);
    ok = ok && enc.device_bytes() <= pl.weight_bytes + pl.workspace_bytes() + (std::size_t{1} << 20U);
    std::printf("%-22s rows %4u  cos mean %.6f min %.6f  relL2 %.5f  proj min %.6f  %.2f ms  dev %.1f MiB  fnv %016llx proj %016llx  %s\n",
                k.name, g.rows, worst.cos_mean, worst.cos_min, worst.rel_l2, proj.cos_min, stats.total_ms,
                static_cast<double>(enc.device_bytes()) / 1048576.0, hash_of(got), static_cast<unsigned long long>(fnv(a)), ok ? "PASS" : "FAIL");
    return ok;
}

// Projector linears at shapes that exercise the remainder launch and the last partial CTA, plain and split, and the
// non-finite report. Every output byte is compared with a separately saved OFF arm.
void bench_linears(Encoder& enc, const char* tag, std::istream* reference, std::ostream* save) {
    vision_toy::Rng rng{977U};
    const unsigned in = 1024;
    std::vector<std::vector<float>> weights;  // the encoder keys its panels by weight address: keep every one alive
    for (const unsigned n : {1024U, 272U, 16U, 1000U}) {
        weights.emplace_back(std::size_t{n} * in);
        std::vector<float>& w = weights.back();
        std::vector<float> b(n);
        for (auto& v : w) v = rng.next() * 0.05F;
        for (auto& v : b) v = rng.next();
        const Tensor tw{w.data(), Tensor::Type::f32, n, in}, tb{b.data(), Tensor::Type::f32, n, 1};
        for (const unsigned rows : {128U, 129U, 1U}) {
            std::vector<float> x(std::size_t{rows} * in), y(std::size_t{rows} * n, -7.0F);
            for (auto& v : x) v = rng.next() * 3.0F;
            enc.linear(tw, tb, x.data(), rows, y.data());
            dense_fixture::linear_reference(reference, save, y, rows, in, n);
            std::printf("LINEAR %s rows %3u in %u n %4u fnv %016llx\n", tag, rows, in, n, static_cast<unsigned long long>(fnv(y)));
            if (rows != 129U || n != 272U) continue;
            x[5U * in + 7U] = 3.0e38F;  // FP16 overflow in one row: the linear must report it
            dense_fixture::require_numeric_failure([&] {
                enc.linear(tw, tb, x.data(), rows, y.data());
            });
            std::printf("NONFINITE %s rows %u n %u reported 1\n", tag, rows, n);
        }
    }
}

void bench(std::istream* reference, std::ostream* save) {
    using C = EncoderConfig;
    {
        const C small = tower(128, 2, 352, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14);
        Tower t = make_tower(small, 31, 48);
        for (const bool split : {false, true}) {
            EncoderOptions opt;
            opt.split_activations = split;
            Encoder enc(small, opt);
            enc.load(t.w);
            bench_linears(enc, split ? "split" : "plain", reference, save);
        }
    }
    C big = tower(1024, 16, 2816, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14);
    big.layers = 32;
    Tower t = make_tower(big, 53, 0);
    const PatchGrid g = make_grid(big, 39, 39, 54, 1);
    const PositionInputs p = default_positions(big, t.w, g);
    for (const bool split : {false}) {  // split is covered by the small towers; one load of this tower is 0.8 GB of panels
        EncoderOptions opt;
        opt.split_activations = split;
        Encoder enc(big, opt);
        enc.load(t.w);
        std::vector<double> ms;
        unsigned long long h = 0;
        EncoderOutput first;
        for (unsigned i = 0; i < 16U; ++i) {
            EncodeStats st;
            const EncoderOutput o = enc.encode(g, p, st);
            const unsigned long long hi = hash_of(o);
            if (i == 0) first = o;
            dense_fixture::require_repeatable(o, first);
            h = hi;
            if (i) ms.push_back(st.total_ms);  // the first forward pays the workspace
        }
        std::sort(ms.begin(), ms.end());
        std::printf("FORWARD %s layers %u width %u rows %u fnv %016llx repeatable %d  ms min %.3f median %.3f max %.3f\n", split ? "split" : "plain",
                    big.layers, big.width, g.rows, h, 1, ms.front(), ms[ms.size() / 2U], ms.back());
    }
}

void schedule_bytes(unsigned side, unsigned terms, const char* path) {
    using C = EncoderConfig;
    dense_fixture::require((side == 32 || side == 64 || side == 128) && (terms == 1 || terms == 2),
                           "expected grid side 32, 64 or 128 and one or two terms");
    auto cfg = tower(1152, 16, 4304, C::Norm::layernorm, C::Mlp::gelu_tanh, C::Pos::rope2d_plus_learned, 16);
    cfg.layers = 27;
    cfg.temporal = 2;
    cfg.final_norm = true;
    cfg.pos_grid = 48;
    auto t = make_tower(cfg, 521);
    const auto g = make_grid(cfg, side, side, 522);
    const auto p = default_positions(cfg, t.w, g);
    EncoderOptions opt;
    opt.split_activations = false;
    opt.attention_terms = terms;
    Encoder enc(cfg, opt);
    enc.load(t.w);
    const auto first = enc.encode(g, p);
    dense_fixture::require(first.hidden.size() == std::size_t(g.rows) * cfg.width &&
                            std::all_of(first.hidden.begin(), first.hidden.end(), [](float v) { return std::isfinite(v); }),
                            "invalid tower output");
    for (unsigned repeat = 0; repeat < 3; ++repeat) {
        EncodeStats st;
        const auto got = enc.encode(g, p, st);
        dense_fixture::require_repeatable(got, first);
        std::printf("schedule grid %u terms %u identity %s allocation %zu timed_ms %.6f\n",
                    side, terms, enc.arithmetic(), enc.device_bytes(), st.total_ms);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(first.hidden.data()), static_cast<std::streamsize>(first.hidden.size() * sizeof(float)));
    out.close();
    dense_fixture::require(static_cast<bool>(out), "failed to save tower output");
}

// ---- EncoderForms gate ----------------------------------------------------------------------------------------------

struct FormRun {
    EncoderOutput out;
    std::vector<float> linear;  // a projector-style linear through the runner (rows 129, in 1024, n 272)
    std::string arithmetic;
};
FormRun run_forms(const Case& k, Tower& t, const PatchGrid& g, const PositionInputs& p, const EncoderForms& forms, unsigned terms) {
    EncoderOptions opt;
    opt.split_activations = k.split;
    opt.attention_terms = terms;
    opt.mlp_workspace_bytes = std::size_t{1} << 20U;
    opt.forms = forms;
    Encoder enc(k.cfg, opt);
    enc.load(t.w);
    FormRun r;
    r.out = enc.encode(g, p);
    dense_fixture::require(enc.encode(g, p).hidden == r.out.hidden, "a form is not repeatable");
    r.arithmetic = enc.arithmetic();
    vision_toy::Rng rng{4411U};
    const unsigned in = 1024, n = 272, rows = 129;
    std::vector<float> w(std::size_t{n} * in), b(n), x(std::size_t{rows} * in);
    for (auto& v : w) v = rng.next() * 0.05F;
    for (auto& v : b) v = rng.next();
    for (auto& v : x) v = rng.next() * 3.0F;
    r.linear.assign(std::size_t{rows} * n, -7.0F);
    enc.linear(Tensor{w.data(), Tensor::Type::f32, n, in}, Tensor{b.data(), Tensor::Type::f32, n, 1}, x.data(), rows, r.linear.data());
    return r;
}
bool same_bits(const FormRun& a, const FormRun& b) {
    const auto eq = [](const std::vector<float>& x, const std::vector<float>& y) {
        return x.size() == y.size() && (x.empty() || std::memcmp(x.data(), y.data(), x.size() * 4U) == 0);
    };
    if (!eq(a.out.hidden, b.out.hidden) || !eq(a.linear, b.linear) || a.out.taps.size() != b.out.taps.size()) return false;
    for (std::size_t i = 0; i < a.out.taps.size(); ++i)
        if (!eq(a.out.taps[i], b.out.taps[i])) return false;
    return true;
}
bool forms_gate(const std::vector<Case>& cases) {
    bool ok = true;
    std::uint64_t seed = 301;
    for (const auto& k : cases) {
        seed += 11U;
        Tower t = make_tower(k.cfg, seed, 48);
        const PatchGrid g = make_grid(k.cfg, k.gh, k.gw, seed + 1U, k.tiles);
        const PositionInputs p = default_positions(k.cfg, t.w, g);
        const EncoderOutput want = reference_encode(k.cfg, t.w, g, p);
        for (const unsigned terms : {1U, 2U}) {
            const FormRun base = run_forms(k, t, g, p, EncoderForms{}, terms);
            // Forms that keep every bit: one at a time, then together.
            struct Named {
                const char* name;
                EncoderForms f;
            };
            std::vector<Named> same(7);
            same[0].name = "hilo";
            same[0].f.hilo = true;
            same[1].name = "mlp_pair";
            same[1].f.mlp_pair = true;
            same[2].name = "norm_wave";
            same[2].f.norm_wave = true;
            same[3].name = "column_fast";
            same[3].f.column_fast = true;
            same[4].name = "pack_tiled";
            same[4].f.pack_tiled = true;
            same[5].name = "stage_f16";
            same[5].f.stage_f16 = true;
            same[6].name = "all-six";
            auto& all = same[6].f;
            all.hilo = all.mlp_pair = all.norm_wave = all.column_fast = all.pack_tiled = all.stage_f16 = true;
            for (const auto& s : same) {
                const FormRun r = run_forms(k, t, g, p, s.f, terms);
                const bool pass = same_bits(r, base) && r.arithmetic == base.arithmetic;
                std::printf("FORM %-22s terms %u %-12s bits %s fnv %016llx\n", k.name, terms, s.name, pass ? "EQUAL" : "DIFFER", hash_of(r.out));
                ok = ok && pass;
            }
            // Keys in storage order: other bits under the reference gate, its own identity, the linears untouched.
            EncoderForms keys;
            keys.key_range = true;
            const FormRun kr = run_forms(k, t, g, p, keys, terms);
            keys.pack_tiled = keys.stage_f16 = true;
            const FormRun tiled = run_forms(k, t, g, p, keys, terms);
            dense_fixture::require(same_bits(tiled, kr) && tiled.arithmetic == kr.arithmetic, "tiled storage-order mismatch");
            Score worst = score(kr.out.hidden, want.hidden, g.rows, k.cfg.width);
            bool pass = worst.pass() && kr.arithmetic != base.arithmetic && kr.linear == base.linear && kr.out.taps.size() == want.taps.size();
            for (std::size_t i = 0; pass && i < want.taps.size(); ++i) pass = score(kr.out.taps[i], want.taps[i], g.rows, k.cfg.width).pass();
            const Score to_base = score(kr.out.hidden, base.out.hidden, g.rows, k.cfg.width);
            std::printf("FORM %-22s terms %u %-12s cos min %.6f relL2 %.5f (to the rotated form: cos min %.6f relL2 %.6f) %s  %s\n", k.name, terms,
                        "key_range", worst.cos_min, worst.rel_l2, to_base.cos_min, to_base.rel_l2, kr.arithmetic.c_str(), pass ? "PASS" : "FAIL");
            ok = ok && pass;
        }
    }
    return ok;
}
// Per-head q/k norm on the runner against the host reference, both norm kinds, rotary and learned positions, every
// head width, a tiled grid; and with every bit-keeping form on (the same bytes).
bool qk_norm_gate() {
    using C = EncoderConfig;
    std::vector<Case> cases;
    cases.push_back({"qk-d64-rms-rope", tower(128, 2, 352, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14), 13, 13, 1, false});
    cases.push_back({"qk-d72-ln-tanh-both", tower(144, 2, 538, C::Norm::layernorm, C::Mlp::gelu_tanh, C::Pos::rope2d_plus_learned, 16), 10, 14, 1, false});
    cases.push_back({"qk-d80-ln-gelu-tiles", tower(400, 5, 640, C::Norm::layernorm, C::Mlp::gelu, C::Pos::learned_interp, 14), 9, 8, 3, false});
    cases.push_back({"qk-d64-rms-heads9", tower(576, 9, 1152, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14), 7, 9, 1, true});
    bool ok = true;
    std::uint64_t seed = 701;
    for (auto& k : cases) {
        k.cfg.qk_norm = true;
        seed += 5U;
        for (const unsigned terms : {1U, 2U}) ok = run(k, seed, terms) && ok;
        Tower t = make_tower(k.cfg, seed, 48);
        const PatchGrid g = make_grid(k.cfg, k.gh, k.gw, seed + 1U, k.tiles);
        const PositionInputs p = default_positions(k.cfg, t.w, g);
        EncoderForms all;
        all.hilo = all.mlp_pair = all.norm_wave = all.column_fast = all.pack_tiled = all.stage_f16 = true;
        const bool pass = same_bits(run_forms(k, t, g, p, all, 2U), run_forms(k, t, g, p, EncoderForms{}, 2U));
        std::printf("FORM %-22s q/k norm with the bit-keeping forms: bits %s\n", k.name, pass ? "EQUAL" : "DIFFER");
        ok = ok && pass;
    }
    return ok;
}
// Packed-cell merge projector on the device (EncoderForms::packed_project): host rows and resident rows give the same
// bytes, and those are the host graph's rows under the reference gate (the activation is the device's FP64 evaluation;
// equal BF16 bytes are reported, not required). Without the form a resident output is refused by name.
bool packed_gate() {
    using C = EncoderConfig;
    if (!Encoder::project_device()) {
        std::puts("FORM packed_project: skipped (STRIX_VISION_PROJECT_DEVICE=0, the host graph)");
        return true;
    }
    auto cfg = tower(128, 2, 352, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 1);
    Tower t = make_tower(cfg, 803);
    constexpr unsigned ratio = 2, mid = 150, out = 48;
    std::vector<float> w1(std::size_t{mid} * cfg.width * ratio * ratio), w2(std::size_t{out} * mid), b1(mid), b2(out);
    vision_toy::Rng rng{804};
    for (float& v : w1) v = rng.next() * 0.03125F;
    for (float& v : w2) v = rng.next() * 0.25F;
    for (float& v : b1) v = rng.next();
    for (float& v : b2) v = rng.next();
    MergeProjector m;
    m.ratio = ratio;
    m.layout = MergeProjector::Layout::packed_cells;
    m.w1 = Tensor{w1.data(), Tensor::Type::f32, mid, std::size_t{cfg.width} * ratio * ratio};
    m.b1 = Tensor{b1.data(), Tensor::Type::f32, mid, 1};
    m.w2 = Tensor{w2.data(), Tensor::Type::f32, out, mid};
    m.b2 = Tensor{b2.data(), Tensor::Type::f32, out, 1};
    bool ok = true;
    for (const bool split : {false, true})
        for (const unsigned offset : {0U, 1U}) {
            EncoderOptions on, off;
            on.split_activations = off.split_activations = split;
            on.forms = off.forms = EncoderForms{};
            on.forms.packed_project = true;
            Encoder dev(cfg, on), host(cfg, off);
            dev.load(t.w);
            host.load(t.w);
            constexpr unsigned gh = 6, gw = 10;
            auto grid = make_grid(cfg, gh, gw, 805);
            if (offset) {  // one leading non-image row: the projector skips it
                grid = make_grid(cfg, 1U, gh * gw + 1U, 806);
            }
            const auto pos = default_positions(cfg, t.w, grid);
            const auto rows_host = host.encode(grid, pos);
            const auto resident = dev.encode_for_projection(grid, pos);
            m.row_offset = offset;
            for (const Activation act : {Activation::gelu, Activation::gelu_tanh, Activation::silu}) {
                m.act = act;
                const unsigned tokens = m.tokens(gh, gw);
                std::vector<float> want(std::size_t{tokens} * out), from_host(want.size()), from_device(want.size());
                host.merge_project(rows_host, gh, gw, m, want.data());  // the host graph through the runner's linears
                dev.merge_project(rows_host, gh, gw, m, from_host.data());
                dev.merge_project(resident, gh, gw, m, from_device.data());
                const Score s = score(from_host, want, tokens, out);
                const bool equal_inputs = std::memcmp(from_host.data(), from_device.data(), want.size() * 4U) == 0;
                const bool bf16_equal = to_bf16_rows(from_host.data(), from_host.size()) == to_bf16_rows(want.data(), want.size());
                bool refused = false;
                try {
                    host.merge_project(resident, gh, gw, m, from_device.data());
                } catch (const std::exception&) {
                    refused = true;  // another runner's resident rows, and the form is off there
                }
                const bool pass = s.pass() && equal_inputs && refused && std::strcmp(dev.arithmetic(), host.arithmetic()) != 0;
                std::printf("FORM packed_project split %d offset %u act %d cos min %.6f relL2 %.6f resident==host-rows %d bf16==host-graph %d %s\n",
                            split ? 1 : 0, offset, static_cast<int>(act), s.cos_min, s.rel_l2, equal_inputs ? 1 : 0, bf16_equal ? 1 : 0,
                            pass ? "PASS" : "FAIL");
                ok = ok && pass;
            }
        }
    return ok;
}

// Explicit qualification gate, separate from the reference-quality test. Run --projector-gate in fresh processes
// with STRIX_VISION_PROJECT_DEVICE=0 and =1; an equality pass alone does not qualify the candidate as a default.
// The oracle is the host activation graph using the same device linears; compare final stored BF16 bytes.
void projector_gate() {
    using C = EncoderConfig;
    auto cfg = tower(128, 2, 352, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 1);
    Tower t = make_tower(cfg, 603);
    constexpr unsigned ratio = 2, p = 15, out = 17;
    std::vector<float> w1(std::size_t{p} * cfg.width * ratio * ratio), w2(std::size_t{out} * p);
    std::vector<float> bias{-16.0F, -10.0F, -8.0F, -6.0F, -5.0F, -4.0F, -3.0F, -1.0F,
                            -0.0F, 0.0F, 1.0F, 3.0F, 5.0F, 8.0F, 16.0F};
    vision_toy::Rng rng{604};
    for (float& v : w1) v = rng.next() * 0.03125F;
    for (float& v : w2) v = rng.next();
    MergeProjector m;
    m.ratio = ratio;
    m.w1 = Tensor{w1.data(), Tensor::Type::f32, p, std::size_t{cfg.width} * ratio * ratio};
    m.b1 = Tensor{bias.data(), Tensor::Type::f32, p, 1};
    m.w2 = Tensor{w2.data(), Tensor::Type::f32, out, p};
    for (bool split : {false, true}) {
        EncoderOptions opt;
        opt.split_activations = split;
        Encoder enc(cfg, opt);
        enc.load(t.w);
        for (unsigned gh : {3U, 4U}) {
            const auto grid = make_grid(cfg, gh, 5U, 605);
            const auto pos = default_positions(cfg, t.w, grid);
            const auto host = enc.encode(grid, pos);
            const auto resident = enc.encode_for_projection(grid, pos);
            dense_fixture::require(enc.pinned_host_bytes() > 0, "pinned staging accounting");
            dense_fixture::require((resident.device_epoch != 0) == Encoder::project_device(), "projector residency policy");
            for (bool row_major : {false, true})
                for (Activation act : {Activation::gelu, Activation::gelu_tanh, Activation::silu}) {
                    m.row_major = row_major;
                    m.act = act;
                    std::vector<float> want(std::size_t{m.tokens(gh, 5U)} * out), got(want.size());
                    enc.DenseOps::merge_project(host, gh, 5U, m, want.data());
                    const auto bytes = to_bf16_rows(want.data(), want.size());
                    enc.merge_project(host, gh, 5U, m, got.data());
                    dense_fixture::require(to_bf16_rows(got.data(), got.size()) == bytes, "host-input projector BF16 mismatch");
                    enc.merge_project(resident, gh, 5U, m, got.data());
                    dense_fixture::require(to_bf16_rows(got.data(), got.size()) == bytes, "resident projector BF16 mismatch");
                }
        }
    }
}

// Query-row slicing bit-exactness gate: verifies that splitting dense vision attention along contiguous
// 128-row-aligned query slices matches an unsliced single dispatch (attn_query_slice_rows = 0) byte for byte
// across BidirPolicy (rotated window) and StoragePolicy (key_range), 1-term (64-row blocks) and 2-term wide
// (128-row blocks), multi-tile non-zero row0, non-multiple tail rows, and the default 4,096-row threshold.
bool query_slice_gate() {
    using C = EncoderConfig;
    const auto eq_bytes = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * 4U) == 0);
    };
    const auto check_case = [&](const char* name, const EncoderConfig& cfg, unsigned gh, unsigned gw, unsigned tiles,
                                unsigned terms, bool key_range, unsigned slice_rows, std::uint64_t seed) {
        Tower t = make_tower(cfg, seed);
        const PatchGrid g = make_grid(cfg, gh, gw, seed + 1U, tiles);
        const PositionInputs p = default_positions(cfg, t.w, g);
        EncoderOptions base_opt;
        base_opt.attention_terms = terms;
        base_opt.forms = EncoderForms{};
        base_opt.forms.key_range = key_range;
        base_opt.attn_query_slice_rows = 0U;
        EncoderOptions sliced_opt = base_opt;
        sliced_opt.attn_query_slice_rows = slice_rows;
        Encoder base_enc(cfg, base_opt), sliced_enc(cfg, sliced_opt);
        base_enc.load(t.w);
        sliced_enc.load(t.w);
        const EncoderOutput want = base_enc.encode(g, p);
        const EncoderOutput got = sliced_enc.encode(g, p);
        const bool pass = eq_bytes(got.hidden, want.hidden) && std::strcmp(sliced_enc.arithmetic(), base_enc.arithmetic()) == 0;
        std::printf("QSLICE %-24s rows %4u tiles %u terms %u keys %d slice %4u bits %s fnv %016llx\n",
                    name, g.rows, tiles, terms, key_range ? 1 : 0, slice_rows, pass ? "EQUAL" : "DIFFER", hash_of(got));
        return pass;
    };
    bool ok = true;
    const C c64 = tower(128, 2, 352, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14);
    const C c72 = tower(144, 2, 538, C::Norm::layernorm, C::Mlp::gelu_tanh, C::Pos::rope2d_plus_learned, 16);
    for (const bool key_range : {false, true}) {
        ok = check_case("d64-tail-289", c64, 17, 17, 1, 1U, key_range, 128U, 901) && ok;
        ok = check_case("d72-wide2-tail-289", c72, 17, 17, 1, 2U, key_range, 128U, 907) && ok;
        ok = check_case("d72-wide2-tiles-320", c72, 20, 16, 2, 2U, key_range, 128U, 913) && ok;
    }
    C c4k = tower(128, 2, 256, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14);
    c4k.layers = 1;
    for (const bool key_range : {false, true})
        ok = check_case("d64-default-4225", c4k, 65, 65, 1, 1U, key_range, EncoderOptions{}.attn_query_slice_rows, 923) && ok;
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    using C = EncoderConfig;
    if (argc == 5 && std::strcmp(argv[1], "--schedule-bytes") == 0) {
        try {
            schedule_bytes(static_cast<unsigned>(std::stoul(argv[2])), static_cast<unsigned>(std::stoul(argv[3])), argv[4]);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "vision-schedule-bytes: FAIL %s\n", e.what());
            return 1;
        }
    }
    if (argc == 2 && std::strcmp(argv[1], "--projector-gate") == 0) {
        try {
            projector_gate();
            std::puts("vision-projector-gate: PASS");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "vision-projector-gate: FAIL %s\n", e.what());
            return 1;
        }
    }
    const bool with_bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const bool save_bench = argc > 1 && std::strcmp(argv[1], "--bench-save-reference") == 0;
    const bool forms = argc == 2 && std::strcmp(argv[1], "--forms-gate") == 0;
    if (argc != 1 && !forms && (!(with_bench || save_bench) || argc != 3)) {
        std::fprintf(stderr, "usage: %s [--forms-gate | --projector-gate | --schedule-bytes GRID TERMS FILE | --bench OFF_REFERENCE | --bench-save-reference OFF_REFERENCE]\n", argv[0]);
        return 1;
    }
    std::vector<Case> cases;
    cases.push_back({"d64-rms-swiglu-rope", tower(128, 2, 352, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14), 13, 13, 1, false});
    cases.push_back({"d64-rms-swiglu-tiles", tower(128, 2, 352, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14), 12, 12, 3, false});
    Case deep{"d72-ln-tanh-both-taps", tower(144, 2, 538, C::Norm::layernorm, C::Mlp::gelu_tanh, C::Pos::rope2d_plus_learned, 16), 10, 14, 1, false};
    deep.cfg.deepstack_taps = {0, 2};
    deep.cfg.final_norm = true;
    cases.push_back(deep);
    cases.push_back({"d72-tiled-tail", deep.cfg, 3, 5, 3, false});
    cases.push_back({"d80-ln-gelu-learned", tower(160, 2, 640, C::Norm::layernorm, C::Mlp::gelu, C::Pos::learned_interp, 14), 9, 7, 1, false});
    cases.push_back({"d64-split", tower(128, 2, 352, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14), 13, 13, 1, true});
    Case embed{"d64-ln-gelu-learned-embed-norm", tower(128, 2, 512, C::Norm::layernorm, C::Mlp::gelu, C::Pos::learned_interp, 14), 9, 11, 1, false};
    embed.cfg.embed_norm = true;  // norm of the embedded rows before block 0 (in-place launch of the block norm kernel)
    embed.cfg.patch_bias = false;
    cases.push_back(embed);
    Case clamp{"d64-swiglu-limit-adj", tower(256, 4, 512, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14), 20, 17, 1, false};
    clamp.cfg.swiglu_limit = 1.0F;
    clamp.cfg.swiglu_gate_first = false;
    clamp.cfg.rope_pairing = C::RopePairing::adjacent;
    cases.push_back(clamp);
    Case mixed{"d96-ln-gelu-mixed-fullattn", tower(192, 2, 512, C::Norm::layernorm, C::Mlp::gelu, C::Pos::rope2d_plus_learned, 14), 10, 12, 3, false};
    mixed.cfg.embed_norm = true;
    mixed.cfg.final_norm = true;
    mixed.cfg.patch_bias = false;
    mixed.cfg.rope_pairing = C::RopePairing::half;
    mixed.cfg.full_attention_layers = {false, true, false};
    cases.push_back(mixed);
    Case d128{"d128-rms-swiglu-rope", tower(256, 2, 512, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14), 10, 10, 1, false};
    d128.cfg.embed_norm = true;
    d128.cfg.qkv_bias = d128.cfg.out_bias = d128.cfg.patch_bias = false;
    d128.cfg.rope_pairing = C::RopePairing::adjacent;
    cases.push_back(d128);
    if (forms) {
        try {
            // The split operand on every shape of the store (remainder tiles, tiled attention, clamp, gate order).
            std::vector<Case> all = cases;
            for (const std::size_t i : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{7}}) {
                Case s = cases[i];
                s.split = true;
                all.push_back(s);
            }
            Case wide{"d64-rms-swiglu-2304", tower(1152, 18, 2304, C::Norm::rmsnorm, C::Mlp::swiglu, C::Pos::rope2d, 14), 9, 9, 1, false};
            all.push_back(wide);  // 144 output tiles of the pair store: 18 full work-groups, no remainder
            wide.name = "d64-rms-swiglu-2304-s";
            wide.split = true;
            all.push_back(wide);
            // 1 MiB permits 384 rows of the padded [1152] half image. Force a short second
            // chunk, with reused zero pads, and an aligned attention output (no compaction).
            all.push_back({"d64-mlp-tail", tower(128, 2, 1025, C::Norm::layernorm, C::Mlp::gelu_tanh, C::Pos::rope2d, 14), 20, 21, 3, false});
            const bool a = forms_gate(all), b = qk_norm_gate(), c = packed_gate(), d = query_slice_gate();
            std::puts(a && b && c && d ? "vision-forms-gate: PASS" : "vision-forms-gate: FAIL");
            return a && b && c && d ? 0 : 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "vision-forms-gate: FAIL %s\n", e.what());
            return 1;
        }
    }
    bool ok = true;
    try {
        std::ifstream reference;
        std::ofstream save;
        if (save_bench) {
            dense_fixture::require(!strix::envcfg::flag("STRIX_F16_DENSE_TAIL", true) &&
                                   !strix::envcfg::flag("STRIX_VISION_GEMM_EPILOGUE", true),
                                   "reference capture requires both dense tail and vision epilogue switches OFF");
            save.open(argv[2], std::ios::binary | std::ios::trunc);
            dense_fixture::require(static_cast<bool>(save), "cannot open reference for writing");
        } else if (with_bench) {
            reference.open(argv[2], std::ios::binary);
            dense_fixture::require(static_cast<bool>(reference), "cannot open OFF reference");
        }
        std::uint64_t seed = 101;
        for (const auto& k : cases) {
            seed += 7U;
            for (const unsigned terms : {1U, 2U}) ok = run(k, seed, terms) && ok;
        }
        ok = query_slice_gate() && ok;
        if (with_bench || save_bench) bench(with_bench ? &reference : nullptr, save_bench ? &save : nullptr);
        if (with_bench) dense_fixture::finish_reference(reference);
        if (save_bench) {
            save.close();
            dense_fixture::require(static_cast<bool>(save), "reference close failed");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        return 1;
    }
    std::puts(ok ? "vision-encoder-hip: PASS" : "vision-encoder-hip: FAIL");
    return ok ? 0 : 1;
}
