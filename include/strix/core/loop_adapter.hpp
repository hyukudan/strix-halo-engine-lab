#pragma once
// Loop adapter sidecar: the trained tensors a looped checkpoint adds over a frozen base (strix/core/loop_plan.hpp).
//
// Models are data: the [loop.adapter] file of a model specification is a safetensors sidecar beside the GGUF base.
// This header maps its tensor names (header only, no payload) onto roles of the shared dense core and validates the
// shapes against the LoopPlan and the trunk dimensions, so an engine binds roles, never names.
//
// Layout read ("gated_workspace" sidecar, version 2):
//   workspace_entry.{norm_a,norm_s}.weight [H]          entry RMSNorm weights
//   workspace_entry.entry_a [Re, 2H], entry_b [H, Re]   low-rank entry over [h ; h0]
//   workspace_entry.g_{mix,state}_base [H], _pass [P-1, H], _rem [P-1, H]   per-pass gates
//   core_steps.<s>.mixer.{norm.weight,gamma,delta_kappa} [H], {gamma,dkappa}_{pass,rem} [P-1, H],
//                        mix_a [Rm, H], mix_b [H, Rm]   cross-pass mixer after core step s
//   core_steps.<s>.layer.<site>.{lora_a [R, in], lora_b [out, R], pass_delta [P-1, R], rem_delta [P-1, R]}
//   coda.<c>.<site>.{lora_a, lora_b}                      plain LoRA on the coda layers (core end + c)
// with s = 0..core layers-1 (physical layer first + s), P = passes_max of the adapter (P-1 conditioning rows).
//
// Arithmetic (host reference below; the HIP/CUDA bodies are compared against it):
//   pass 0 = the stock layers; anchor a = residual stream after layer first-1, m = stream after each pass.
//   slots: pi = clamp(p-1), ri = clamp(T-1-p), clamped to 0..min(rows-1, max(0, trained_passes-2)).
//   entry (pass p >= 1, state s = m of pass p-1): ns = rms(s; norm_s), na = rms(a; norm_a),
//     s^ = ns * rms_of(a) / rms_of(ns), x = a + tanh(gs) (s^ - a) + gm * entry_b entry_a [ns ; na],
//     gs/gm = base + pass[pi] + rem[ri].
//   mixer before every core layer of pass p, u = rms(m of pass p-1; norm): x += dk * x + g * mix_b mix_a u.
//   core layers of pass p >= 1 restart the residual stream at x and keep their own KV / recurrent state.
//   core LoRA: y += alpha/r * B diag(1 + pass_delta[pi] + rem_delta[ri]) A x; coda LoRA: y += alpha/r * B A x.
//   after the last pass: extrapolate from the previous pass on inlier channels, RMS kept (loopcd_row_reference),
//   omega 0.15 for T >= 3 on thinking rows.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "strix/core/loop_plan.hpp"

namespace strix::core {

inline constexpr bool loop_adapter_semantics_known = true;

// One tensor of the sidecar header (name, dtype, row-major extents, payload byte range).
struct AdapterTensorInfo {
    std::string name, dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset = 0, bytes = 0;
};

// Projection sites of the dense trunk an adapter may adapt (GDN layers: linear_attn.*, full attention: self_attn.*).
enum class AdapterSite : std::uint8_t {
    gdn_qkv, gdn_a, gdn_b, gdn_out, attn_q, attn_k, attn_v, attn_o, mlp_up, mlp_down, count
};
inline constexpr std::string_view adapter_site_name(AdapterSite s) {
    constexpr std::string_view names[] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
        "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.up_proj", "mlp.down_proj"};
    return names[static_cast<unsigned>(s)];
}

struct AdapterLora {
    const AdapterTensorInfo* a = nullptr;           // [rank, in]
    const AdapterTensorInfo* b = nullptr;           // [out, rank]
    const AdapterTensorInfo* pass_delta = nullptr;  // [P-1, rank] (core steps only)
    const AdapterTensorInfo* rem_delta = nullptr;   // [P-1, rank]
    std::uint64_t in = 0, out = 0, rank = 0;
};

struct AdapterMixer {
    const AdapterTensorInfo *norm = nullptr, *gamma = nullptr, *delta_kappa = nullptr;
    const AdapterTensorInfo *gamma_pass = nullptr, *gamma_rem = nullptr, *dkappa_pass = nullptr,
                            *dkappa_rem = nullptr;
    const AdapterTensorInfo *mix_a = nullptr, *mix_b = nullptr;  // [Rm, H], [H, Rm]
};

struct AdapterEntry {
    const AdapterTensorInfo *norm_a = nullptr, *norm_s = nullptr, *entry_a = nullptr, *entry_b = nullptr;
    const AdapterTensorInfo *g_mix_base = nullptr, *g_mix_pass = nullptr, *g_mix_rem = nullptr;
    const AdapterTensorInfo *g_state_base = nullptr, *g_state_pass = nullptr, *g_state_rem = nullptr;
};

struct AdapterLayer {
    unsigned layer = 0;  // physical layer index
    bool core = false;   // inside the looped range (conditioned LoRA + mixer) or coda (plain LoRA)
    std::map<AdapterSite, AdapterLora> lora;
    std::optional<AdapterMixer> mixer;
};

// The mapped sidecar. Pointers refer into `tensors` (keep the map alive and unmoved-from while bound).
struct LoopAdapterMap {
    std::vector<AdapterTensorInfo> tensors;
    unsigned hidden = 0, entry_rank = 0, mixer_rank = 0, lora_rank = 0, conditioning_rows = 0;
    unsigned anchor_layer = 0;  // h0 = output of layer first-1 (the mixer anchor)
    AdapterEntry entry;
    std::vector<AdapterLayer> layers;  // core layers first..last, then coda layers in order
    std::uint64_t parameters = 0, payload_bytes = 0;

    [[nodiscard]] const AdapterLayer* find(unsigned layer) const {
        for (const auto& l : layers) if (l.layer == layer) return &l;
        return nullptr;
    }
    [[nodiscard]] unsigned max_passes() const { return conditioning_rows + 1U; }
};

namespace loop_adapter_detail {
[[noreturn]] inline void bad(const std::string& name, const std::string& why) {
    throw std::invalid_argument("loop adapter tensor " + name + ": " + why);
}
inline bool starts(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
inline std::string dims(const std::vector<std::uint64_t>& s) {
    std::string out = "[";
    for (std::size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
    return out + "]";
}
inline void want(const AdapterTensorInfo& t, std::initializer_list<std::uint64_t> shape) {
    if (!std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end()))
        bad(t.name, "shape " + dims(t.shape) + " expected " + dims(std::vector<std::uint64_t>(shape)));
}
inline std::uint64_t elements(const AdapterTensorInfo& t) {
    std::uint64_t n = 1;
    for (const auto d : t.shape) n *= d;
    return n;
}
inline std::optional<AdapterSite> site_of(std::string_view s) {
    for (unsigned i = 0; i < static_cast<unsigned>(AdapterSite::count); ++i)
        if (s == adapter_site_name(static_cast<AdapterSite>(i))) return static_cast<AdapterSite>(i);
    return std::nullopt;
}
// "<prefix>.<n>.<rest>" -> n, rest
inline bool split_index(std::string_view name, std::string_view prefix, unsigned& n, std::string_view& rest) {
    if (!loop_adapter_detail::starts(name, prefix)) return false;
    name.remove_prefix(prefix.size());
    const auto dot = name.find('.');
    if (dot == 0 || dot == std::string_view::npos) return false;
    unsigned v = 0;
    for (const char c : name.substr(0, dot)) {
        if (c < '0' || c > '9' || v > 100000U) return false;
        v = v * 10U + static_cast<unsigned>(c - '0');
    }
    n = v;
    rest = name.substr(dot + 1);
    return true;
}
}  // namespace loop_adapter_detail

// Maps and validates a sidecar header for `plan` (looped range first..end-1) over a trunk of `hidden` width.
// Every tensor must be F32/BF16/F16 and claimed by a role; unknown names, shape mismatches, a mixer missing on a
// core step and coda layers past the trunk are std::invalid_argument naming the tensor.
[[nodiscard]] inline LoopAdapterMap map_loop_adapter(std::vector<AdapterTensorInfo> tensors, const LoopPlan& plan,
                                                     unsigned hidden) {
    using namespace loop_adapter_detail;
    if (plan.end <= plan.first || plan.first == 0) throw std::invalid_argument("loop adapter needs a looped range after layer 0");
    LoopAdapterMap m;
    m.tensors = std::move(tensors);
    m.hidden = hidden;
    m.anchor_layer = plan.first - 1U;
    const unsigned core_layers = plan.end - plan.first;
    std::map<unsigned, AdapterLayer> core, coda;
    for (const auto& t : m.tensors) {
        if (t.dtype != "F32" && t.dtype != "BF16" && t.dtype != "F16") bad(t.name, "dtype " + t.dtype);
        m.parameters += elements(t);
        m.payload_bytes += t.bytes;
        std::string_view name = t.name, rest;
        unsigned n = 0;
        if (loop_adapter_detail::starts(name, "workspace_entry.")) {
            const auto f = name.substr(16);
            auto& e = m.entry;
            const AdapterTensorInfo** slot = f == "norm_a.weight" ? &e.norm_a : f == "norm_s.weight" ? &e.norm_s
                : f == "entry_a" ? &e.entry_a : f == "entry_b" ? &e.entry_b : f == "g_mix_base" ? &e.g_mix_base
                : f == "g_mix_pass" ? &e.g_mix_pass : f == "g_mix_rem" ? &e.g_mix_rem
                : f == "g_state_base" ? &e.g_state_base : f == "g_state_pass" ? &e.g_state_pass
                : f == "g_state_rem" ? &e.g_state_rem : nullptr;
            if (!slot) bad(t.name, "unknown entry field");
            *slot = &t;
            continue;
        }
        const bool is_core = split_index(name, "core_steps.", n, rest);
        const bool is_coda = !is_core && split_index(name, "coda.", n, rest);
        if (!is_core && !is_coda) bad(t.name, "unknown role");
        const unsigned layer = is_core ? plan.first + n : plan.end + n;
        if (is_core && n >= core_layers) bad(t.name, "core step past the looped range");
        if (is_coda && layer >= plan.layers) bad(t.name, "coda layer past the trunk");
        auto& l = (is_core ? core : coda)[layer];
        l.layer = layer;
        l.core = is_core;
        if (is_core && loop_adapter_detail::starts(rest, "mixer.")) {
            if (!l.mixer) l.mixer.emplace();
            auto& x = *l.mixer;
            const auto f = rest.substr(6);
            const AdapterTensorInfo** slot = f == "norm.weight" ? &x.norm : f == "gamma" ? &x.gamma
                : f == "delta_kappa" ? &x.delta_kappa : f == "gamma_pass" ? &x.gamma_pass
                : f == "gamma_rem" ? &x.gamma_rem : f == "dkappa_pass" ? &x.dkappa_pass
                : f == "dkappa_rem" ? &x.dkappa_rem : f == "mix_a" ? &x.mix_a : f == "mix_b" ? &x.mix_b : nullptr;
            if (!slot) bad(t.name, "unknown mixer field");
            *slot = &t;
            continue;
        }
        if (is_core) {
            if (!loop_adapter_detail::starts(rest, "layer.")) bad(t.name, "unknown core role");
            rest.remove_prefix(6);
        }
        const auto dot = rest.rfind('.');
        if (dot == std::string_view::npos) bad(t.name, "unknown site");
        const auto site = site_of(rest.substr(0, dot));
        if (!site) bad(t.name, "unknown projection site");
        auto& lora = l.lora[*site];
        const auto f = rest.substr(dot + 1);
        if (f == "lora_a") lora.a = &t;
        else if (f == "lora_b") lora.b = &t;
        else if (is_core && f == "pass_delta") lora.pass_delta = &t;
        else if (is_core && f == "rem_delta") lora.rem_delta = &t;
        else bad(t.name, "unknown LoRA field");
    }
    // Entry: ranks and conditioning rows come from the data, then every shape is checked against them.
    auto& e = m.entry;
    for (const auto* p : {e.norm_a, e.norm_s, e.entry_a, e.entry_b, e.g_mix_base, e.g_mix_pass, e.g_mix_rem,
                          e.g_state_base, e.g_state_pass, e.g_state_rem})
        if (!p) throw std::invalid_argument("loop adapter: workspace_entry is incomplete");
    if (e.entry_a->shape.size() != 2 || e.g_mix_pass->shape.size() != 2) bad(e.entry_a->name, "rank-2 expected");
    m.entry_rank = static_cast<unsigned>(e.entry_a->shape[0]);
    m.conditioning_rows = static_cast<unsigned>(e.g_mix_pass->shape[0]);
    const std::uint64_t h = hidden, P = m.conditioning_rows, Re = m.entry_rank;
    want(*e.norm_a, {h}); want(*e.norm_s, {h}); want(*e.entry_a, {Re, 2 * h}); want(*e.entry_b, {h, Re});
    for (const auto* p : {e.g_mix_base, e.g_state_base}) want(*p, {h});
    for (const auto* p : {e.g_mix_pass, e.g_mix_rem, e.g_state_pass, e.g_state_rem}) want(*p, {P, h});
    if (m.max_passes() < plan.passes)
        throw std::invalid_argument("loop adapter conditions " + std::to_string(m.max_passes()) +
                                    " passes, plan asks " + std::to_string(plan.passes));
    // Core steps: one mixer each, conditioned LoRA.
    for (unsigned s = 0; s < core_layers; ++s) {
        const auto it = core.find(plan.first + s);
        if (it == core.end() || !it->second.mixer)
            throw std::invalid_argument("loop adapter: core step " + std::to_string(s) + " has no mixer");
        const auto& x = *it->second.mixer;
        for (const auto* p : {x.norm, x.gamma, x.delta_kappa, x.gamma_pass, x.gamma_rem, x.dkappa_pass, x.dkappa_rem,
                              x.mix_a, x.mix_b})
            if (!p) throw std::invalid_argument("loop adapter: core step " + std::to_string(s) + " mixer incomplete");
        if (x.mix_a->shape.empty()) bad(x.mix_a->name, "rank-2 expected");
        const std::uint64_t Rm = x.mix_a->shape[0];
        if (m.mixer_rank == 0) m.mixer_rank = static_cast<unsigned>(Rm);
        if (Rm != m.mixer_rank) bad(x.mix_a->name, "mixer rank differs between steps");
        for (const auto* p : {x.norm, x.gamma, x.delta_kappa}) want(*p, {h});
        for (const auto* p : {x.gamma_pass, x.gamma_rem, x.dkappa_pass, x.dkappa_rem}) want(*p, {P, h});
        want(*x.mix_a, {Rm, h}); want(*x.mix_b, {h, Rm});
    }
    for (auto* group : {&core, &coda})
        for (auto& [layer, l] : *group) {
            for (auto& [site, lora] : l.lora) {
                const std::string where = "layer " + std::to_string(layer) + " " + std::string(adapter_site_name(site));
                if (!lora.a || !lora.b) throw std::invalid_argument("loop adapter: " + where + " lacks lora_a/lora_b");
                if (lora.a->shape.size() != 2 || lora.b->shape.size() != 2) bad(lora.a->name, "rank-2 expected");
                lora.rank = lora.a->shape[0];
                lora.in = lora.a->shape[1];
                lora.out = lora.b->shape[0];
                want(*lora.b, {lora.out, lora.rank});
                if (m.lora_rank == 0) m.lora_rank = static_cast<unsigned>(lora.rank);
                if (lora.rank != m.lora_rank) bad(lora.a->name, "LoRA rank differs between sites");
                if (l.core) {
                    if (!lora.pass_delta || !lora.rem_delta)
                        throw std::invalid_argument("loop adapter: " + where + " lacks pass/rem conditioning");
                    want(*lora.pass_delta, {P, lora.rank}); want(*lora.rem_delta, {P, lora.rank});
                }
                const bool gdn = site <= AdapterSite::gdn_out;
                if (gdn && (l.lora.count(AdapterSite::attn_q) != 0 || l.lora.count(AdapterSite::attn_o) != 0))
                    bad(lora.a->name, "GDN and attention sites on one layer");
                const bool reads_hidden = site != AdapterSite::gdn_out && site != AdapterSite::attn_o &&
                                          site != AdapterSite::mlp_down;
                if (reads_hidden && lora.in != h)
                    bad(lora.a->name, "input width " + std::to_string(lora.in) + " is not the hidden width");
                if (!reads_hidden && lora.out != h)
                    bad(lora.b->name, "output width " + std::to_string(lora.out) + " is not the hidden width");
            }
            m.layers.push_back(std::move(l));
        }
    return m;
}


// ---- host reference of the adapter arithmetic (FP32, fixed order) ----
inline constexpr float kAdapterNormEps = 1e-5F;  // adapter RMSNorm (plain weight, not 1+w)
inline constexpr float kAdapterRmsEps = 1e-6F;   // RMS matching / outlier guard
inline constexpr float kAdapterOutlierRms = 8.0F;

struct AdapterSlots { unsigned pass = 0, remaining = 0; };
// Conditioning rows of pass p (1..T-1) of a T-pass run; `trained_passes` = T_max of the checkpoint.
[[nodiscard]] inline AdapterSlots adapter_slots(unsigned p, unsigned T, unsigned rows, unsigned trained_passes) {
    if (p == 0 || p >= T || rows == 0) throw std::invalid_argument("adapter_slots: pass outside 1..T-1");
    const unsigned cap = std::min(rows - 1U, trained_passes >= 2 ? trained_passes - 2U : 0U);
    return {std::min(p - 1U, cap), std::min(T - 1U - p, cap)};
}
inline float mean_square(std::span<const float> x) {
    double acc = 0.0;
    for (const float v : x) acc += static_cast<double>(v) * static_cast<double>(v);
    return static_cast<float>(acc / static_cast<double>(x.size()));
}
inline void rms_norm_reference(std::span<const float> x, std::span<const float> w, std::span<float> out) {
    const float r = 1.0F / std::sqrt(mean_square(x) + kAdapterNormEps);
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * r * w[i];
}
// out = base + pass_rows[slot.pass] + rem_rows[slot.remaining] (rows of width n), tanh when `squash`.
inline void fold_gate(std::span<const float> base, std::span<const float> pass_rows, std::span<const float> rem_rows,
                      AdapterSlots slot, bool squash, std::span<float> out) {
    const std::size_t n = base.size();
    for (std::size_t i = 0; i < n; ++i) {
        const float v = base[i] + pass_rows[slot.pass * n + i] + rem_rows[slot.remaining * n + i];
        out[i] = squash ? std::tanh(v) : v;
    }
}
// y (=|+=) B diag(rank_scale) (A x), A [r, in], B [out, r].
inline void low_rank_row(std::span<const float> x, std::span<const float> a, std::span<const float> b,
                         std::span<const float> rank_scale, std::span<float> y, std::span<float> scratch,
                         bool accumulate) {
    const std::size_t in = x.size(), out = y.size(), rank = rank_scale.size();
    if (a.size() != rank * in || b.size() != out * rank || scratch.size() < rank)
        throw std::invalid_argument("low_rank_row: extents");
    for (std::size_t r = 0; r < rank; ++r) {
        float acc = 0.0F;
        for (std::size_t i = 0; i < in; ++i) acc += a[r * in + i] * x[i];
        scratch[r] = acc * rank_scale[r];
    }
    for (std::size_t o = 0; o < out; ++o) {
        float acc = 0.0F;
        for (std::size_t r = 0; r < rank; ++r) acc += b[o * rank + r] * scratch[r];
        y[o] = accumulate ? y[o] + acc : acc;
    }
}
// Per-rank LoRA scale: alpha/r * (1 + pass_delta[pi] + rem_delta[ri]) on core steps, alpha/r on the coda (null deltas).
inline void lora_rank_scale(float alpha, std::span<const float> pass_delta, std::span<const float> rem_delta,
                            AdapterSlots slot, std::span<float> out) {
    const std::size_t rank = out.size();
    const float s = rank ? alpha / static_cast<float>(rank) : 0.0F;
    for (std::size_t r = 0; r < rank; ++r)
        out[r] = pass_delta.empty() ? s
                                    : s * (1.0F + pass_delta[slot.pass * rank + r] + rem_delta[slot.remaining * rank + r]);
}
struct EntryRow {  // folded for one pass: gate_state already through tanh
    std::span<const float> norm_a, norm_s, entry_a, entry_b, gate_state, gate_mix;
};
// x = a + gs (s^ - a) + gm * entry_b entry_a [ns ; na]; scratch >= 3H + rank.
inline void entry_row_reference(std::span<const float> anchor, std::span<const float> state, const EntryRow& w,
                                std::span<float> x, std::span<float> scratch) {
    const std::size_t h = anchor.size(), rank = w.entry_b.size() / h;
    const auto cat = scratch.subspan(0, 2 * h), delta = scratch.subspan(2 * h, h), tmp = scratch.subspan(3 * h, rank);
    rms_norm_reference(state, w.norm_s, cat.subspan(0, h));
    rms_norm_reference(anchor, w.norm_a, cat.subspan(h, h));
    const float ratio = std::sqrt(mean_square(anchor) + kAdapterRmsEps) /
                        std::sqrt(mean_square(cat.subspan(0, h)) + kAdapterRmsEps);
    const std::vector<float> ones(rank, 1.0F);
    low_rank_row(cat, w.entry_a, w.entry_b, ones, delta, tmp, false);
    for (std::size_t i = 0; i < h; ++i)
        x[i] = anchor[i] + w.gate_state[i] * (cat[i] * ratio - anchor[i]) + w.gate_mix[i] * delta[i];
}
struct MixerRow { std::span<const float> norm, mix_a, mix_b, gamma, kappa; };  // folded for one pass
// x += dk * x + g * mix_b mix_a rms(m_prev); scratch >= 2H + rank.
inline void mixer_row_reference(std::span<float> x, std::span<const float> m_prev, const MixerRow& w,
                                std::span<float> scratch) {
    const std::size_t h = x.size(), rank = w.mix_b.size() / h;
    const auto u = scratch.subspan(0, h), delta = scratch.subspan(h, h), tmp = scratch.subspan(2 * h, rank);
    rms_norm_reference(m_prev, w.norm, u);
    const std::vector<float> ones(rank, 1.0F);
    low_rank_row(u, w.mix_a, w.mix_b, ones, delta, tmp, false);
    for (std::size_t i = 0; i < h; ++i) x[i] = x[i] + w.kappa[i] * x[i] + w.gamma[i] * delta[i];
}
// Extrapolation after the last pass: inlier channels (|m| <= 8 rms(m)) move omega * (m - m_ref), then are rescaled
// to the inlier mean square of m; outliers and non-thinking rows keep m. omega 0: identity.
inline void loopcd_row_reference(std::span<const float> m, std::span<const float> m_ref, float omega, bool thinking,
                                 std::span<float> out) {
    const std::size_t h = m.size();
    std::copy(m.begin(), m.end(), out.begin());
    if (omega == 0.0F || !thinking) return;
    const float lim = kAdapterOutlierRms * std::sqrt(mean_square(m) + kAdapterRmsEps);
    double src = 0.0, ref = 0.0;
    std::size_t n = 0;
    for (std::size_t i = 0; i < h; ++i) {
        if (std::fabs(m[i]) > lim) continue;
        out[i] = m[i] + omega * (m[i] - m_ref[i]);
        src += static_cast<double>(out[i]) * static_cast<double>(out[i]);
        ref += static_cast<double>(m[i]) * static_cast<double>(m[i]);
        ++n;
    }
    const double count = static_cast<double>(std::max<std::size_t>(n, 1));
    const float scale = static_cast<float>(std::sqrt(ref / count + double{kAdapterRmsEps}) /
                                           std::sqrt(src / count + double{kAdapterRmsEps}));
    for (std::size_t i = 0; i < h; ++i) if (std::fabs(m[i]) <= lim) out[i] *= scale;
}

// Standard LoRA term over one row: y[out] += scale * B (A x), scale = alpha / rank. FP32 accumulation, fixed order
// (rank-major dot, then out rows), the host reference the HIP/CUDA bodies are compared against.
inline void lora_row_reference(std::span<const float> x, std::span<const float> a, std::span<const float> b,
                               std::size_t rank, float scale, std::span<float> y, std::span<float> scratch) {
    const std::size_t in = x.size(), out = y.size();
    if (a.size() != rank * in || b.size() != out * rank || scratch.size() < rank)
        throw std::invalid_argument("lora_row_reference: extents");
    for (std::size_t r = 0; r < rank; ++r) {
        float acc = 0.0F;
        for (std::size_t i = 0; i < in; ++i) acc += a[r * in + i] * x[i];
        scratch[r] = acc;
    }
    for (std::size_t o = 0; o < out; ++o) {
        float acc = 0.0F;
        for (std::size_t r = 0; r < rank; ++r) acc += b[o * rank + r] * scratch[r];
        y[o] += scale * acc;
    }
}

// ---- host pack: the sidecar folded for one depth, in the layout of the trunk checkpoint ----
//
// Per-pass conditioning is folded on the host (it depends only on the pass and the depth): gate_state = tanh(base +
// pass + rem), gate_mix / gamma / kappa = base + pass + rem, core LoRA B x diag(alpha/r (1 + pass_delta + rem_delta)),
// coda LoRA B x alpha/r. An engine uploads the matrices into its dense family and runs rmsnorm / dense / pointwise.
//
// The adapter was trained on the grouped GDN value-head order (value head j reads key head j / ratio); a trunk
// checkpoint that stores its value heads tiled (value head j reads key head j % key_heads, model data
// attention.gdn.value_head_order = "tiled") gets the value-head rows of the qkv V part, of a and b, and the value-head
// columns of out_proj's lora_a in its own order.
struct ValueHeadOrder {
    unsigned key_heads = 0, value_heads = 0, key_dim = 0, value_dim = 0;
    bool tiled = false;
};
// Grouped index of the value head stored at `stored` in tiled order.
[[nodiscard]] inline unsigned grouped_value_head(unsigned stored, unsigned key_heads, unsigned value_heads) {
    const unsigned ratio = value_heads / key_heads;
    return (stored % key_heads) * ratio + stored / key_heads;
}
namespace loop_adapter_detail {
// Rows [first, first + heads * width) of a row-major [*][cols] matrix, grouped order -> tiled order.
inline void tile_head_rows(std::vector<float>& m, std::size_t cols, std::size_t first, const ValueHeadOrder& o,
                           std::size_t width) {
    const auto begin = m.begin() + static_cast<std::ptrdiff_t>(first * cols);
    const std::vector<float> src(begin, begin + static_cast<std::ptrdiff_t>(std::size_t{o.value_heads} * width * cols));
    for (unsigned t = 0; t < o.value_heads; ++t) {
        const auto g = grouped_value_head(t, o.key_heads, o.value_heads);
        std::copy_n(src.begin() + static_cast<std::ptrdiff_t>(g * width * cols), width * cols,
                    begin + static_cast<std::ptrdiff_t>(t * width * cols));
    }
}
// Columns [0, heads * width) of every row of a row-major [rows][cols] matrix, grouped order -> tiled order.
inline void tile_head_cols(std::vector<float>& m, std::size_t rows, std::size_t cols, const ValueHeadOrder& o,
                           std::size_t width) {
    std::vector<float> src(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        const auto row = m.begin() + static_cast<std::ptrdiff_t>(r * cols);
        std::copy_n(row, cols, src.begin());
        for (unsigned t = 0; t < o.value_heads; ++t) {
            const auto g = grouped_value_head(t, o.key_heads, o.value_heads);
            std::copy_n(src.begin() + static_cast<std::ptrdiff_t>(g * width), width,
                        row + static_cast<std::ptrdiff_t>(t * width));
        }
    }
}
inline float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1U, exp = (h >> 10) & 0x1FU, man = h & 0x3FFU;
    float v = 0.0F;
    if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
    else if (exp == 31) v = man ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else v = std::ldexp(static_cast<float>(man | 0x400U), static_cast<int>(exp) - 25);
    return sign ? -v : v;
}
}  // namespace loop_adapter_detail

// The payload of one sidecar tensor (F32 / BF16 / F16, little-endian) as FP32; `file` = the mapped file (absolute
// offsets, as weights::read_safetensors reports them).
[[nodiscard]] inline std::vector<float> decode_adapter_tensor(const AdapterTensorInfo& t, const std::byte* file) {
    std::uint64_t n = 1;
    for (const auto d : t.shape) n *= d;
    const std::uint64_t width = t.dtype == "F32" ? 4U : 2U;
    if (t.bytes != n * width) loop_adapter_detail::bad(t.name, "payload bytes do not match the shape");
    std::vector<float> out(static_cast<std::size_t>(n));
    const std::byte* p = file + t.offset;
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (width == 4U) {
            std::uint32_t u = 0;
            for (unsigned b = 0; b < 4U; ++b) u |= std::uint32_t(std::to_integer<std::uint8_t>(p[4 * i + b])) << (8U * b);
            std::memcpy(&out[i], &u, 4);
            continue;
        }
        const auto h = static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[2 * i]) |
                                                  (std::to_integer<std::uint8_t>(p[2 * i + 1]) << 8U));
        if (t.dtype == "BF16") {
            const std::uint32_t u = std::uint32_t{h} << 16U;
            std::memcpy(&out[i], &u, 4);
        } else {
            out[i] = loop_adapter_detail::half_to_float(h);
        }
    }
    return out;
}

struct AdapterMatrix {  // row-major [rows][cols] = a projection [outputs][inputs]
    std::vector<float> w;
    unsigned rows = 0, cols = 0;
};
struct AdapterLoraPack {
    AdapterSite site{};
    AdapterMatrix a;               // [rank][in]
    std::vector<AdapterMatrix> b;  // [out][rank] x diag(rank scale): pass 1..T-1 (core), or one (coda)
};
struct AdapterMixerPass { std::vector<float> gamma, kappa; };
struct AdapterLayerPack {
    unsigned layer = 0;
    bool core = false;
    std::vector<AdapterLoraPack> lora;
    std::vector<float> mixer_norm;          // core steps
    AdapterMatrix mix_a, mix_b;             // [Rm][H], [H][Rm]
    std::vector<AdapterMixerPass> mixer;    // pass 1..T-1
    [[nodiscard]] const AdapterLoraPack* find(AdapterSite s) const {
        for (const auto& l : lora) if (l.site == s) return &l;
        return nullptr;
    }
};
struct AdapterEntryPass { std::vector<float> gate_state, gate_mix; };  // gate_state through tanh
struct LoopAdapterPack {
    unsigned hidden = 0, passes = 0, trained_passes = 0;
    float omega = 0.0F;                  // extrapolation after the last pass at this depth (0: none)
    std::vector<float> norm_a, norm_s;
    AdapterMatrix entry_a_state, entry_a_anchor, entry_b;  // entry_a [Re][2H] split into its [ns] and [na] halves
    std::vector<AdapterEntryPass> entry;  // pass 1..T-1
    std::vector<AdapterLayerPack> layers;
    [[nodiscard]] const AdapterLayerPack* find(unsigned layer) const {
        for (const auto& l : layers) if (l.layer == layer) return &l;
        return nullptr;
    }
};
// The depth and the checkpoint data the pack folds for (strix/core/loop_plan.hpp LoopSpec adapter fields).
struct LoopAdapterDepth {
    unsigned passes = 0, trained_passes = 0, omega_min_passes = 2;
    float lora_alpha = 0.0F, omega = 0.0F;
};

// Folds the mapped sidecar for `depth` (2 <= passes <= map.max_passes()). `file` = the mapped sidecar file.
[[nodiscard]] inline LoopAdapterPack build_loop_adapter_pack(const LoopAdapterMap& m, const std::byte* file,
                                                             const LoopAdapterDepth& depth, const ValueHeadOrder& order) {
    using loop_adapter_detail::bad;
    const unsigned T = depth.passes, H = m.hidden, rows = m.conditioning_rows;
    if (T < 2 || T > m.max_passes()) throw std::invalid_argument("loop adapter pack: depth outside 2..max passes");
    if (depth.trained_passes < 1) throw std::invalid_argument("loop adapter pack: trained_passes must be >= 1");
    if (order.tiled && (order.key_heads == 0 || order.value_heads % order.key_heads != 0))
        throw std::invalid_argument("loop adapter pack: value heads are not a multiple of key heads");
    const auto get = [&](const AdapterTensorInfo* t) { return decode_adapter_tensor(*t, file); };
    const auto matrix = [&](const AdapterTensorInfo* t) {
        return AdapterMatrix{get(t), static_cast<unsigned>(t->shape[0]), static_cast<unsigned>(t->shape[1])};
    };
    LoopAdapterPack p;
    p.hidden = H;
    p.passes = T;
    p.trained_passes = depth.trained_passes;
    p.omega = T >= depth.omega_min_passes ? depth.omega : 0.0F;
    const auto& e = m.entry;
    p.norm_a = get(e.norm_a);
    p.norm_s = get(e.norm_s);
    {
        const auto a = matrix(e.entry_a);
        p.entry_a_state = {std::vector<float>(std::size_t{a.rows} * H), a.rows, H};
        p.entry_a_anchor = p.entry_a_state;
        for (std::size_t r = 0; r < a.rows; ++r) {
            std::copy_n(a.w.begin() + static_cast<std::ptrdiff_t>(r * 2 * H), H,
                        p.entry_a_state.w.begin() + static_cast<std::ptrdiff_t>(r * H));
            std::copy_n(a.w.begin() + static_cast<std::ptrdiff_t>(r * 2 * H + H), H,
                        p.entry_a_anchor.w.begin() + static_cast<std::ptrdiff_t>(r * H));
        }
    }
    p.entry_b = matrix(e.entry_b);
    const auto gs_base = get(e.g_state_base), gs_pass = get(e.g_state_pass), gs_rem = get(e.g_state_rem);
    const auto gm_base = get(e.g_mix_base), gm_pass = get(e.g_mix_pass), gm_rem = get(e.g_mix_rem);
    for (unsigned pass = 1; pass < T; ++pass) {
        const auto slot = adapter_slots(pass, T, rows, depth.trained_passes);
        AdapterEntryPass ep{std::vector<float>(H), std::vector<float>(H)};
        fold_gate(gs_base, gs_pass, gs_rem, slot, true, ep.gate_state);
        fold_gate(gm_base, gm_pass, gm_rem, slot, false, ep.gate_mix);
        p.entry.push_back(std::move(ep));
    }
    for (const auto& l : m.layers) {
        AdapterLayerPack lp;
        lp.layer = l.layer;
        lp.core = l.core;
        if (l.mixer) {
            const auto& x = *l.mixer;
            lp.mixer_norm = get(x.norm);
            lp.mix_a = matrix(x.mix_a);
            lp.mix_b = matrix(x.mix_b);
            const auto g = get(x.gamma), gp = get(x.gamma_pass), gr = get(x.gamma_rem);
            const auto k = get(x.delta_kappa), kp = get(x.dkappa_pass), kr = get(x.dkappa_rem);
            for (unsigned pass = 1; pass < T; ++pass) {
                const auto slot = adapter_slots(pass, T, rows, depth.trained_passes);
                AdapterMixerPass mp{std::vector<float>(H), std::vector<float>(H)};
                fold_gate(g, gp, gr, slot, false, mp.gamma);
                fold_gate(k, kp, kr, slot, false, mp.kappa);
                lp.mixer.push_back(std::move(mp));
            }
        }
        for (const auto& [site, lora] : l.lora) {
            if (!(depth.lora_alpha > 0.0F)) throw std::invalid_argument("loop adapter pack: LoRA present but lora_alpha unset");
            AdapterLoraPack pk;
            pk.site = site;
            pk.a = matrix(lora.a);
            auto b = matrix(lora.b);
            if (order.tiled) {
                const std::size_t kq = std::size_t{order.key_heads} * order.key_dim;
                const std::size_t vw = std::size_t{order.value_heads} * order.value_dim;
                if (site == AdapterSite::gdn_qkv) {
                    if (b.rows != 2 * kq + vw) bad(lora.b->name, "qkv rows differ from the trunk's GDN geometry");
                    loop_adapter_detail::tile_head_rows(b.w, b.cols, 2 * kq, order, order.value_dim);
                } else if (site == AdapterSite::gdn_a || site == AdapterSite::gdn_b) {
                    if (b.rows != order.value_heads) bad(lora.b->name, "rows differ from the value heads");
                    loop_adapter_detail::tile_head_rows(b.w, b.cols, 0, order, 1);
                } else if (site == AdapterSite::gdn_out) {
                    if (pk.a.cols != vw) bad(lora.a->name, "columns differ from the trunk's GDN value width");
                    loop_adapter_detail::tile_head_cols(pk.a.w, pk.a.rows, pk.a.cols, order, order.value_dim);
                }
            }
            const std::size_t rank = lora.rank;
            std::vector<float> scale(rank);
            const auto fold = [&](std::span<const float> sc) {
                AdapterMatrix out = b;
                for (std::size_t o = 0; o < out.rows; ++o)
                    for (std::size_t r = 0; r < rank; ++r) out.w[o * rank + r] = b.w[o * rank + r] * sc[r];
                return out;
            };
            if (l.core) {
                const auto pd = get(lora.pass_delta), rd = get(lora.rem_delta);
                for (unsigned pass = 1; pass < T; ++pass) {
                    lora_rank_scale(depth.lora_alpha, pd, rd, adapter_slots(pass, T, rows, depth.trained_passes), scale);
                    pk.b.push_back(fold(scale));
                }
            } else {
                lora_rank_scale(depth.lora_alpha, {}, {}, {}, scale);
                pk.b.push_back(fold(scale));
            }
            lp.lora.push_back(std::move(pk));
        }
        p.layers.push_back(std::move(lp));
    }
    return p;
}

// Logical bytes of a complete per-pass walk. Count committed state separately from
// matrix read/write traffic and from the weights read on each visit.
namespace loop_bytes {
[[nodiscard]] inline std::size_t add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) throw std::overflow_error("loop byte sum overflow");
    return a + b;
}
[[nodiscard]] inline std::size_t mul(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a) throw std::overflow_error("loop byte product overflow");
    return a * b;
}

struct Layer {
    std::size_t weights = 0;
    bool recurrent = false;
};

struct Footprint {
    std::size_t kv_plane = 0;          // one layer's K or V at capacity
    std::uint32_t kv_per_position = 0;
    std::size_t kv_capacity = 0;
    std::size_t recurrent = 0;         // matrix + convolution, no rollback scratch
    std::size_t extra_per_pass = 0;    // KV + recurrent for the repeated range only
    std::size_t extra_state = 0;
    std::size_t matrix_rw = 0;
    std::size_t visited_weights = 0;
    std::size_t adapter_resident = 0;

    void adapter_weight(std::size_t bytes, unsigned visits) {
        adapter_resident = add(adapter_resident, bytes);
        visited_weights = add(visited_weights, mul(bytes, visits));
    }
};

[[nodiscard]] inline Footprint measure(const LoopPlan& plan, std::span<const Layer> layers,
                                       std::size_t head, std::size_t positions, std::size_t plane_row,
                                       std::size_t matrix, std::size_t conv, std::size_t shadow_row = 0) {
    if (!plan.valid() || layers.size() != plan.layers || plan.kv != LoopKv::per_pass || plan.state != LoopState::per_pass)
        throw std::invalid_argument("loop footprint requires one layer record per physical layer and per-pass state");
    Footprint out;
    out.visited_weights = head;  // final norm and head, once
    std::size_t recurrent = 0, core_recurrent = 0;
    for (unsigned l = 0; l < plan.layers; ++l) {
        const unsigned visits = plan.is_core(l) ? plan.passes : 1U;
        out.visited_weights = add(out.visited_weights, mul(layers[l].weights, visits));
        if (layers[l].recurrent) {
            recurrent += visits;  // bounded by plan.valid()
            if (plan.is_core(l)) ++core_recurrent;
        }
    }
    const auto kv_row = add(mul(2U, plane_row), shadow_row);
    const auto per_position = mul(plan.visits() - recurrent, kv_row);
    if (per_position > std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("loop KV bytes per position overflow");
    out.kv_per_position = static_cast<std::uint32_t>(per_position);
    out.kv_plane = mul(positions, plane_row);
    out.kv_capacity = mul(positions, per_position);
    const auto state = add(matrix, conv);
    out.recurrent = mul(recurrent, state);
    out.matrix_rw = mul(2U, mul(recurrent, matrix));
    (void)add(out.kv_capacity, out.recurrent);  // the complete committed state must fit as well
    const auto core_kv = mul(plan.core_width() - core_recurrent, kv_row);
    out.extra_per_pass = add(mul(core_recurrent, state), mul(positions, core_kv));
    out.extra_state = mul(plan.passes - 1U, out.extra_per_pass);
    return out;
}
}  // namespace loop_bytes

// A physical-layer image or slot has neither the later passes nor the thinking cursor.
inline void require_single_pass_state(bool looped, const char* operation) {
    if (looped)
        throw std::logic_error(std::string(operation) + ": single-pass state omits loop passes and thinking state");
}

inline void require_loop_start(bool slots_configured, unsigned committed, unsigned pending) {
    if (slots_configured) throw std::logic_error("load_loop_adapter: single-pass slots already configured");
    if (committed || pending) throw std::logic_error("load_loop_adapter: reset the single-pass sequence first");
}

inline void require_fixed_loop_exit(const LoopPlan& plan) {
    if (plan.selective() || plan.exit != LoopExit::fixed)
        throw std::invalid_argument("looped depth: the depth adapter requires fixed exit, no selective exit");
}

// Rows inside a thinking block (the extrapolation's row gate): the row of the opening token and every row after it
// up to, not including, the closing token. The state carries across windows of one sequence (advance after commit).
struct ThinkingRows {
    std::uint32_t open = ~0U, close = ~0U;
    bool inside = false;
    [[nodiscard]] bool enabled() const { return open != ~0U && close != ~0U; }
    void validate(std::uint32_t vocab) const {
        if ((open == ~0U) != (close == ~0U))
            throw std::invalid_argument("thinking rows require both opening and closing token IDs");
        if (!enabled()) return;
        if (open == close) throw std::invalid_argument("thinking token IDs must be distinct");
        if (open >= vocab || close >= vocab) throw std::invalid_argument("thinking token ID outside vocabulary");
    }
    static constexpr std::size_t mask_rows = std::numeric_limits<std::uint64_t>::digits;

    // Both representations preview the window. Only the caller committing it advances inside.
    [[nodiscard]] bool mark_mask(const std::uint32_t* tokens, std::size_t n, std::uint64_t& mask) const {
        if (n > mask_rows) throw std::invalid_argument("thinking mask requires at most 64 rows");
        mask = 0;
        return scan(tokens, n, [&](std::size_t r, bool active) {
            if (active) mask |= std::uint64_t{1} << r;
        });
    }
    // Each bit records the state *after* consuming that row's delimiter. A rejected
    // suffix must not open or close the next window, including when all rows are discarded.
    void commit_mask(std::uint64_t mask, std::size_t keep) {
        if (keep > mask_rows) throw std::invalid_argument("thinking prefix requires at most 64 rows");
        if (keep) inside = enabled() && ((mask >> (keep - 1U)) & 1U) != 0U;
    }

    // flags[r] = 1 for thinking rows of the window `tokens` (n rows) from the current state; returns the state after it.
    bool mark(const std::uint32_t* tokens, std::size_t n, std::uint8_t* flags) const {
        return scan(tokens, n, [&](std::size_t r, bool active) { flags[r] = active ? 1U : 0U; });
    }

    // Commits the window: advances `inside` over it and returns its thinking rows (a host mirror of an engine's
    // committed rows, for accounting).
    std::size_t commit(const std::uint32_t* tokens, std::size_t n) {
        std::size_t rows = 0;
        inside = scan(tokens, n, [&](std::size_t, bool active) { rows += active ? 1U : 0U; });
        return rows;
    }

private:
    template <class Emit>
    bool scan(const std::uint32_t* tokens, std::size_t n, Emit emit) const {
        bool in = inside;
        for (std::size_t r = 0; r < n; ++r) {
            if (tokens[r] == open) in = true;
            else if (tokens[r] == close) in = false;
            emit(r, enabled() && in);
        }
        return in;
    }
};

// The single-token markers of a chat template's thinking block, looked up in the model's vocabulary when the ids are
// not given.
inline constexpr std::string_view kThinkingOpenMarker = "<think>", kThinkingCloseMarker = "</think>";

// `lookup(text)` is the id of the vocabulary token with exactly that text (any id >= vocab: absent). The rows are
// enabled only when both markers resolve to distinct ids inside the vocabulary.
template <class Lookup>
[[nodiscard]] ThinkingRows thinking_rows_from_vocabulary(Lookup&& lookup, std::uint32_t vocab) {
    ThinkingRows rows;
    const std::uint32_t open = lookup(kThinkingOpenMarker), close = lookup(kThinkingCloseMarker);
    if (open < vocab && close < vocab && open != close) {
        rows.open = open;
        rows.close = close;
    }
    return rows;
}

// The thinking rows of one request as the engine committed them: every prompt row the caller passes (the rows that
// ran: a request cancelled inside its prompt passes the executed prefix), then every generated id that was fed back
// (all but the last one, which no row consumed). The extrapolation of a looped depth runs on exactly these
// rows, so generated == 0 with thinking rows enabled means it never ran during decode: the prompt closed the block
// (inside_after_prompt false and no later opening marker) or the reply never opened one.
struct ThinkingRowAccount {
    std::uint64_t prompt = 0, generated = 0;
    std::uint64_t fed = 0;  // generated ids a row consumed (all but the last): 0 when the reply is one token or none
    bool inside_after_prompt = false;
    // (Appended last, so positional initialisers of the leading fields stay valid.)
    std::uint64_t emitted = 0;  // generated ids: 0 = the request produced no token, 1 = the reply is its first token
};
[[nodiscard]] inline ThinkingRowAccount account_thinking_rows(ThinkingRows rows, std::span<const std::uint32_t> prompt,
                                                              std::span<const std::uint32_t> generated) {
    ThinkingRowAccount account;
    rows.inside = false;
    account.prompt = rows.commit(prompt.data(), prompt.size());
    account.inside_after_prompt = rows.enabled() && rows.inside;
    account.emitted = generated.size();
    if (!generated.empty()) {
        account.fed = generated.size() - 1U;
        account.generated = rows.commit(generated.data(), generated.size() - 1U);
    }
    return account;
}

// ---- selective exit (LoopPlan::selective, --loop-exit on) ----
// Sidecar layout ("selective_exit" adapter, one set per exit pass k = plan.exit_min_passes .. plan.passes-1):
//   loop.exit.p<k>.{norm [H], w1 [R, H+1], b1 [R], w2 [1, R], b2 [1]}                     exit head
//   loop.bridge.p<k>.{norm [H], down [Rb, H], gate [Rb, H], up [H, Rb], alpha [1]}         bridge into the coda
//   loop.coda_lora.p<k>.layers.<l>.<site>.{A [r, in], B [out, r]}                          coda LoRA, scale 1
// Arithmetic (FP32, fixed order; h = hidden after core pass k, h_prev = after pass k-1, the core input for k = 1):
//   head:   x = [rms(h; norm) ; |h - h_prev| / (|h| + 1e-6)], logit = w2 silu(w1 x + b1) + b2   (rms eps 1e-6)
//   exit:   logit > log(t / (1 - t)) (LoopPlan::exits); the row skips core passes k+1..passes
//   bridge: n = rms(h; norm), coda input = h + tanh(alpha) * up (silu(gate n) * down n)   (hidden only: the rest of
//           the row's pass-k stream, e.g. residual blocks, is kept as is)
//   coda:   y += B A x on the listed sites of rows that exited after pass k; rows running every pass use the stock
//           coda (no exit tensors).
struct ExitHeadRoles {
    const AdapterTensorInfo *norm = nullptr, *w1 = nullptr, *b1 = nullptr, *w2 = nullptr, *b2 = nullptr;
};
struct ExitBridgeRoles {
    const AdapterTensorInfo *norm = nullptr, *down = nullptr, *gate = nullptr, *up = nullptr, *alpha = nullptr;
};
struct ExitCodaLora {
    unsigned layer = 0;
    std::string site;  // projection name of the family (wq, wk, wv, wo, router, ...)
    const AdapterTensorInfo *a = nullptr, *b = nullptr;
};
struct ExitPassRoles {
    unsigned pass = 0;  // exit after this many core passes
    ExitHeadRoles head;
    ExitBridgeRoles bridge;
    std::vector<ExitCodaLora> coda;  // ordered by (layer, site)
};
// The mapped exit sidecar. Pointers refer into `tensors` (keep the map alive and unmoved-from while bound).
struct ExitAdapterMap {
    std::vector<AdapterTensorInfo> tensors;
    unsigned hidden = 0, head_rank = 0, bridge_rank = 0, lora_rank = 0;
    std::vector<ExitPassRoles> passes;  // exit passes in order
    std::uint64_t parameters = 0;

    [[nodiscard]] const ExitPassRoles* find(unsigned pass) const {
        for (const auto& p : passes) if (p.pass == pass) return &p;
        return nullptr;
    }
};

namespace loop_adapter_detail {
// "<digits>" at the start of s -> n, rest after the digits.
inline bool leading_index(std::string_view s, unsigned& n, std::string_view& rest) {
    std::size_t i = 0;
    std::uint64_t v = 0;
    while (i < s.size() && i < 6 && s[i] >= '0' && s[i] <= '9') v = v * 10U + static_cast<unsigned>(s[i++] - '0');
    if (i == 0) return false;
    n = static_cast<unsigned>(v);
    rest = s.substr(i);
    return true;
}
}  // namespace loop_adapter_detail

// Maps and validates a selective-exit sidecar for `plan` (looped) over a trunk of `hidden` width: a full head and
// bridge for every exit pass, coda LoRA pairs on coda layers only (end..layers-1), one rank per role kind. Unknown
// names, passes outside the plan, missing roles and shape mismatches are std::invalid_argument naming the tensor.
[[nodiscard]] inline ExitAdapterMap map_exit_adapter(std::vector<AdapterTensorInfo> tensors, const LoopPlan& plan,
                                                     unsigned hidden) {
    using namespace loop_adapter_detail;
    if (!plan.looped() || plan.exit_min_passes == 0 || plan.exit_min_passes >= plan.passes || hidden == 0)
        throw std::invalid_argument("selective-exit adapter: needs a looped plan above loop.exit.min_passes");
    ExitAdapterMap m;
    m.tensors = std::move(tensors);
    m.hidden = hidden;
    const std::uint64_t H = hidden;
    std::map<unsigned, ExitPassRoles> by_pass;
    std::map<std::pair<std::pair<unsigned, unsigned>, std::string>, ExitCodaLora> coda;  // ((pass, layer), site)
    const auto matrix = [](const AdapterTensorInfo& t) {
        if (t.shape.size() != 2 || t.shape[0] == 0 || t.shape[1] == 0) bad(t.name, "shape " + dims(t.shape));
    };
    for (const auto& t : m.tensors) {
        if (t.dtype != "F32" && t.dtype != "BF16" && t.dtype != "F16") bad(t.name, "dtype " + t.dtype);
        const std::string_view n = t.name;
        std::string_view rest;
        unsigned k = 0;
        const auto pass_of = [&](std::string_view prefix) {
            if (!starts(n, prefix) || !leading_index(n.substr(prefix.size()), k, rest) || rest.empty() || rest[0] != '.')
                return false;
            if (k < plan.exit_min_passes || k >= plan.passes) bad(t.name, "exit pass outside the plan");
            rest.remove_prefix(1);
            by_pass[k].pass = k;
            return true;
        };
        if (pass_of("loop.exit.p")) {
            auto& h = by_pass[k].head;
            if (rest == "norm") { want(t, {H}); h.norm = &t; }
            else if (rest == "w1") {
                matrix(t);
                if (t.shape[1] != H + 1) bad(t.name, "shape " + dims(t.shape) + " expected [R," + std::to_string(H + 1) + "]");
                h.w1 = &t;
            } else if (rest == "b1") h.b1 = &t;
            else if (rest == "w2") h.w2 = &t;
            else if (rest == "b2") { want(t, {1}); h.b2 = &t; }
            else bad(t.name, "unknown exit-head role");
        } else if (pass_of("loop.bridge.p")) {
            auto& b = by_pass[k].bridge;
            if (rest == "norm") { want(t, {H}); b.norm = &t; }
            else if (rest == "down" || rest == "gate") {
                matrix(t);
                if (t.shape[1] != H) bad(t.name, "shape " + dims(t.shape) + " expected [Rb," + std::to_string(H) + "]");
                (rest == "down" ? b.down : b.gate) = &t;
            } else if (rest == "up") b.up = &t;
            else if (rest == "alpha") { want(t, {1}); b.alpha = &t; }
            else bad(t.name, "unknown bridge role");
        } else if (pass_of("loop.coda_lora.p")) {
            unsigned layer = 0;
            std::string_view tail;
            if (!starts(rest, "layers.") || !leading_index(rest.substr(7), layer, tail) || tail.size() < 4 || tail[0] != '.')
                bad(t.name, "expected layers.<l>.<site>.{A,B}");
            tail.remove_prefix(1);
            const auto dot = tail.rfind('.');
            const std::string_view site = dot == std::string_view::npos ? "" : tail.substr(0, dot);
            const std::string_view ab = dot == std::string_view::npos ? "" : tail.substr(dot + 1);
            if (site.empty() || (ab != "A" && ab != "B")) bad(t.name, "expected <site>.{A,B}");
            if (layer < plan.end || layer >= plan.layers) bad(t.name, "coda LoRA outside the coda layers");
            matrix(t);
            auto& e = coda[{{k, layer}, std::string(site)}];
            e.layer = layer;
            e.site = std::string(site);
            (ab == "A" ? e.a : e.b) = &t;
        } else {
            bad(t.name, "not a selective-exit role");
        }
        m.parameters += elements(t);
    }
    const auto rank = [](unsigned& slot, std::uint64_t r, const AdapterTensorInfo& t) {
        if (slot == 0) slot = static_cast<unsigned>(r);
        else if (slot != r) bad(t.name, "rank " + std::to_string(r) + " differs from " + std::to_string(slot));
    };
    for (const auto& [key, e] : coda) {
        if (!e.a || !e.b) bad((e.a ? e.a : e.b)->name, "LoRA pair incomplete");
        if (e.b->shape[1] != e.a->shape[0]) bad(e.b->name, "rank differs from its A");
        rank(m.lora_rank, e.a->shape[0], *e.a);
        by_pass[key.first.first].coda.push_back(e);
    }
    for (unsigned k = plan.exit_min_passes; k < plan.passes; ++k) {
        const auto it = by_pass.find(k);
        const std::string tag = "loop.*.p" + std::to_string(k);
        if (it == by_pass.end()) bad(tag, "exit pass without tensors");
        auto& p = it->second;
        const auto& h = p.head;
        const auto& b = p.bridge;
        if (!h.norm || !h.w1 || !h.b1 || !h.w2 || !h.b2) bad(tag, "exit head incomplete (norm, w1, b1, w2, b2)");
        if (!b.norm || !b.down || !b.gate || !b.up || !b.alpha) bad(tag, "bridge incomplete (norm, down, gate, up, alpha)");
        const std::uint64_t R = h.w1->shape[0];
        want(*h.b1, {R});
        want(*h.w2, {1, R});
        rank(m.head_rank, R, *h.w1);
        const std::uint64_t Rb = b.down->shape[0];
        want(*b.gate, {Rb, H});
        want(*b.up, {H, Rb});
        rank(m.bridge_rank, Rb, *b.down);
        m.passes.push_back(std::move(p));
    }
    return m;
}

// Host reference of the exit head (layout above). `scratch` >= H + 1 + R floats.
[[nodiscard]] inline float exit_head_logit_reference(std::span<const float> h, std::span<const float> h_prev,
                                                     std::span<const float> norm, std::span<const float> w1,
                                                     std::span<const float> b1, std::span<const float> w2, float b2,
                                                     std::span<float> scratch) {
    const std::size_t H = h.size(), R = b1.size();
    if (h_prev.size() != H || norm.size() != H || w1.size() != R * (H + 1) || w2.size() != R ||
        scratch.size() < H + 1 + R)
        throw std::invalid_argument("exit_head_logit_reference: extents");
    const float r = 1.0F / std::sqrt(mean_square(h) + kAdapterRmsEps);
    double dd = 0.0, hh = 0.0;
    for (std::size_t i = 0; i < H; ++i) {
        scratch[i] = h[i] * r * norm[i];
        const double d = static_cast<double>(h[i]) - static_cast<double>(h_prev[i]);
        dd += d * d;
        hh += static_cast<double>(h[i]) * static_cast<double>(h[i]);
    }
    scratch[H] = static_cast<float>(std::sqrt(dd)) / (static_cast<float>(std::sqrt(hh)) + kAdapterRmsEps);
    float logit = b2;
    for (std::size_t j = 0; j < R; ++j) {
        float acc = b1[j];
        for (std::size_t i = 0; i <= H; ++i) acc += w1[j * (H + 1) + i] * scratch[i];
        const float act = acc / (1.0F + std::exp(-acc));
        scratch[H + 1 + j] = act;
        logit += w2[j] * act;
    }
    return logit;
}

// Host reference of the exit bridge: out = h + tanh(alpha) * up (silu(gate n) * down n), n = rms(h; norm).
// `scratch` >= H + Rb floats; out may not alias h.
inline void exit_bridge_row_reference(std::span<const float> h, std::span<const float> norm, std::span<const float> down,
                                      std::span<const float> gate, std::span<const float> up, float alpha,
                                      std::span<float> out, std::span<float> scratch) {
    const std::size_t H = h.size(), Rb = H ? down.size() / H : 0;
    if (norm.size() != H || down.size() != Rb * H || gate.size() != Rb * H || up.size() != H * Rb || out.size() != H ||
        scratch.size() < H + Rb)
        throw std::invalid_argument("exit_bridge_row_reference: extents");
    const float r = 1.0F / std::sqrt(mean_square(h) + kAdapterRmsEps);
    for (std::size_t i = 0; i < H; ++i) scratch[i] = h[i] * r * norm[i];
    for (std::size_t j = 0; j < Rb; ++j) {
        float g = 0.0F, d = 0.0F;
        for (std::size_t i = 0; i < H; ++i) {
            g += gate[j * H + i] * scratch[i];
            d += down[j * H + i] * scratch[i];
        }
        scratch[H + j] = g / (1.0F + std::exp(-g)) * d;
    }
    const float ta = std::tanh(alpha);
    for (std::size_t i = 0; i < H; ++i) {
        float acc = 0.0F;
        for (std::size_t j = 0; j < Rb; ++j) acc += up[i * Rb + j] * scratch[H + j];
        out[i] = h[i] + ta * acc;
    }
}

}  // namespace strix::core
