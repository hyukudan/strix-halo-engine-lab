#pragma once
// ERNIE 5.5 Flash Preview device residual sites and head (model adapter on shared families; the bindings the
// ernie_dev2 fixtures `hc` and `head` proved bitwise against the host engine calls):
//   ResidualSite  == engine.cpp FirstRowReference::block run_site (checkpoint contract): hc_core mixes (Sinkhorn, F32
//                    fn rows: the checkpoint's feature-major plane transposed at load), FP32 collapse, BF16 RMS with the
//                    rounded numerator over the FP32 variance (serial reference reduction = the host's bits), then the
//                    expansion with the branch output.
//   Head          == engine.cpp head_input + the CLI head (lm_head BF16 store, MultiMax checkpoint hinges): hc_core head
//                    site (pre-only mixes, BF16 collapse), BF16 RMS (serial reference), BF16 lm_head on the shared row
//                    sweep with the BF16 store, core::enqueue_logit_hinges. Both compact and full-row picks
//                    use the shared first-maximum rule.
#include "core/bf16_lm_head.hpp"
#include "core/hc_collapse_rms.hpp"
#include "core/hip_screened_head.hpp"
#include "core/multimax_reference.hpp"
#include "ernie/hip/device_weights.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#include "strix/core/head_readback.hpp"
#include "strix/hc/hc_ref.hpp"
#include "strix/hip_rot_lut_family.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::ernie::device {

namespace hcc = core::hc;
namespace norm = ops::norm;

inline constexpr unsigned kHidden = 4096U, kStreams = 4U, kFlat = kStreams * kHidden, kSiteMix = 24U, kSinkhorn = 20U;
inline constexpr float kHcEps = 1.0e-6F;
inline constexpr hc::Spec kSiteSpec{.streams = 4, .hidden = 0, .site = hc::Site::sublayer, .comb = hc::Comb::sinkhorn,
                                    .sinkhorn_iters = 0, .fn = hc::FnType::f32, .store = hc::Store::bf16,
                                    .post_magnitude = 2.0F, .norm_eps_outside_sqrt = true};
inline constexpr hc::Spec kHeadSpec{.streams = 4, .hidden = 0, .site = hc::Site::head, .comb = hc::Comb::sinkhorn,
                                    .sinkhorn_iters = 0, .fn = hc::FnType::f32, .store = hc::Store::bf16,
                                    .post_magnitude = 2.0F, .norm_eps_outside_sqrt = false};

// The checkpoint's feature-major fn plane [flat][mix] as mix-major rows [mix][flat] (load-time data).
inline const float* fn_rows(Weights& w, const std::string& name, unsigned mix) {
    const auto fn = w.host_values(name, std::size_t{kFlat} * mix);
    std::vector<float> rows(fn.size());
    for (unsigned j = 0; j < mix; ++j)
        for (unsigned f = 0; f < kFlat; ++f) rows[std::size_t{j} * kFlat + f] = fn[std::size_t{f} * mix + j];
    return w.upload_floats(rows);
}

inline const std::uint16_t* gain_bits(Weights& w, const std::string& name) {
    const auto gain = w.host_values(name, kHidden);
    std::vector<std::uint16_t> bits(kHidden);
    for (unsigned i = 0; i < kHidden; ++i) bits[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(gain[i]) >> 16U);
    auto* d = static_cast<std::uint16_t*>(w.allocate(bits.size() * sizeof(std::uint16_t)));
    check(hipMemcpy(d, bits.data(), bits.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice), "upload gain");
    return d;
}

using SiteMix = hcc::MixRow<kSiteSpec>;

// Transient buffers of one residual site call (mixes and partial sums) for up to `rows` rows. One object serves
// every ResidualSite of a rank: the sites run one at a time on one stream, and collapse() -> expand() of one site is the
// only span that reads the mixes back (the owner never interleaves another site's collapse in between).
struct SiteScratch {
    SiteScratch(Weights& w, unsigned max_rows)
        : rows(max_rows), mix(static_cast<SiteMix*>(w.allocate(sizeof(SiteMix) * max_rows))),
          partial(static_cast<float*>(w.allocate(sizeof(float) * hcc::mix_partial_floats<kSiteSpec>(max_rows, kHidden)))) {}
    [[nodiscard]] std::size_t bytes() const {
        return sizeof(SiteMix) * rows + sizeof(float) * hcc::mix_partial_floats<kSiteSpec>(rows, kHidden);
    }
    unsigned rows;
    SiteMix* mix;
    float* partial;
};

class ResidualSite {
public:
    // prefix "model.layers.L.self_attention_hyper_connection." / "...mlp_hyper_connection.", gain the norm weight name;
    // `scratch` (shared by the sites of the owner) must outlive the site and bounds the rows of one call.
    ResidualSite(Weights& w, const std::string& prefix, const std::string& gain, const SiteScratch& scratch)
        : scratch_(&scratch), fn_(fn_rows(w, prefix + "mapping_proj.weight", kSiteMix)),
          base_(w.vector(prefix + "bias", kSiteMix)), gain_(gain_bits(w, gain)) {
        std::vector<float> scale(3);
        const char* names[] = {"alpha_pre", "alpha_post", "alpha_res"};
        for (unsigned i = 0; i < 3U; ++i) scale[i] = w.host_values(prefix + names[i], 1).front();
        scale_ = w.upload_floats(scale);
    }
    // streams [rows][4][4096] -> normalized [rows][4096] (BF16 values), the branch input.
    hipError_t collapse(const float* streams, unsigned rows, float* normalized, hipStream_t s) const {
        if (rows == 0U || rows > scratch_->rows) return hipErrorInvalidValue;
        using Norm = norm::DeclaredSqrtOf<norm::Bf16RoundedNumeratorTraits>;
        return hcc::enqueue_mix_collapse_rms<kSiteSpec, hc::Store::f32, Norm, kHidden>(
            streams, fn_, base_, scale_, rows, kSinkhorn, kHcEps, kHcEps, gain_, kHcEps, scratch_->mix,
            scratch_->partial, normalized, s);
    }
    // next [rows][4][4096] = expansion of the branch output with the streams and the mixes of collapse().
    hipError_t expand(const float* branch, const float* streams, unsigned rows, float* next, hipStream_t s) const {
        return hcc::enqueue_expand<kSiteSpec>(hcc::SubSum{branch, nullptr, nullptr}, streams, scratch_->mix, rows, kHidden, next, s);
    }

private:
    const SiteScratch* scratch_;
    const float* fn_;
    const float* base_;
    const std::uint16_t* gain_;
    const float* scale_ = nullptr;
};

class Head {
public:
    // screen = false: no screened head (tokens() always declines), e.g. a vocabulary share of the pair TP pass, whose
    // pick needs the maximum value as well as the id.
    Head(Weights& w, unsigned max_rows, bool screen = true)
        : max_rows_(max_rows), fn_(fn_rows(w, "model.mhc_contract.hc_head_fn", kStreams)),
          base_(w.vector("model.mhc_contract.hc_head_base", kStreams)),
          scale_(w.vector("model.mhc_contract.hc_head_scale", 1)), gain_(gain_bits(w, "model.norm.weight")),
          lm_head_(w.matrix("lm_head.weight")) {
        w.host().read("model.lm_head.multimax_ranges", hinges_.thresholds);
        w.host().read("model.lm_head.multimax_ts", hinges_.gains);
        vocab_ = lm_head_.view.outputs;
        mix_ = static_cast<Mix*>(w.allocate(sizeof(Mix) * max_rows));
        partial_ = static_cast<float*>(w.allocate(sizeof(float) * hcc::mix_partial_floats<kHeadSpec>(max_rows, kHidden)));
        row_ = static_cast<float*>(w.allocate(sizeof(float) * std::size_t{max_rows} * kHidden));
        logits_ = static_cast<float*>(w.allocate(sizeof(float) * std::size_t{max_rows} * vocab_));
        if (screen) build_screen(max_rows);
    }
    [[nodiscard]] unsigned vocab() const { return vocab_; }
    // The vocabulary projection from a bound rot-lut matrix (strix/hip_rot_lut_family.hpp; ernie/hip/rot_lut_device.hpp):
    // rows() then evaluates the integer form of the pack entry on the same normalised rows, in place of the BF16
    // lm_head sweep, and tokens() declines (the screen is a plane of the BF16 matrix). The logits carry the pack's
    // numerical identity for every launch of this head. The view must stay resident while the head launches.
    void bind_rot_lut(Weights& w, const ::strix::hip_rot_lut::MatrixView& view) {
        if (view.rows != vocab_ || view.columns != kHidden)
            throw std::invalid_argument("ERNIE head: the rot-lut matrix is not this head's vocabulary x hidden");
        namespace rl = ::strix::hip_rot_lut;
        rot_lut_scratch_.codes = static_cast<std::uint32_t*>(w.allocate(sizeof(std::uint32_t) * rl::a8_code_words(max_rows_, kHidden)));
        rot_lut_scratch_.scales = static_cast<float*>(w.allocate(sizeof(float) * rl::a8_scales(max_rows_, kHidden)));
        rot_lut_ = view;
    }
    [[nodiscard]] bool rot_lut_bound() const { return rot_lut_.rows != 0U; }
    // streams [rows][4][4096] -> logits [rows][vocab] after MultiMax (device, logits()).
    hipError_t rows(const float* streams, unsigned rows, hipStream_t s) const {
        if (rows == 0U || rows > max_rows_) return hipErrorInvalidValue;
        hipError_t e = prepare(streams, rows, s);
        if (e == hipSuccess)
            e = rot_lut_bound() ? ::strix::hip_rot_lut::family::project_rows(rot_lut_, row_, rows, rot_lut_scratch_, logits_, s)
                                : linear<true>(lm_head_, row_, logits_, rows, s);
        if (e == hipSuccess) e = core::enqueue_logit_hinges(rows, vocab_, logits_, hinges_, false, s);
        return e;
    }
    [[nodiscard]] const float* logits() const { return logits_; }

    // Greedy ids of `rows` rows (<= screen_lanes()) by the shared EXACT screened head on the BF16 lm_head with the
    // MultiMax hinges as its unimodal post-transform: the same ids as rows() + first_argmax by construction
    // (core/screened_head.hpp). Waits for the device. False (ids unset): no screen, too many rows, or a non-finite
    // status; the caller then runs rows() and first_argmax.
    bool tokens(const float* streams, unsigned rows, std::span<std::uint32_t> ids, hipStream_t s) const {
        if (rot_lut_bound() || !screen_ || rows == 0U || rows > screen_->max_lanes() || ids.size() < rows) return false;
        check(prepare(streams, rows, s), "head mix");
        check(screen_->enqueue_lanes(row_, rows, kHidden, reply_device_, s), "screened head");
        check(hipStreamSynchronize(s), "screened head sync");
        for (unsigned r = 0; r < rows; ++r)
            if (replies_.get()[r].status != 0U) return false;
        for (unsigned r = 0; r < rows; ++r) ids[r] = replies_.get()[r].token;
        return true;
    }
    [[nodiscard]] unsigned screen_lanes() const { return screen_ ? screen_->max_lanes() : 0U; }

private:
    using Mix = hcc::MixRow<kHeadSpec>;
    using Screen = core::hip_screened_head::ResidentScreen;
    struct HostFree {
        void operator()(HipGreedyRowsReply* p) const noexcept { (void)hipHostFree(p); }
    };

    hipError_t prepare(const float* streams, unsigned rows, hipStream_t s) const {
        return hcc::enqueue_mix_collapse_rms<kHeadSpec, hc::Store::bf16, norm::Bf16DeclaredSqrtTraits, kHidden>(
            streams, fn_, base_, scale_, rows, 0U, kHcEps, kHcEps, gain_, kHcEps, mix_, partial_, row_, s);
    }
    // The screen of the BF16 lm_head (8-bit plane, ~0.88 GB) with the hinges as its post-transform; lanes = one pass-1
    // group of this device (one plane read per call). STRIX_SCREENED_HEAD=0, an unsupported shape or hinges the
    // unimodal proof refuses: no screen, every step runs the full head.
    void build_screen(unsigned max_rows) {
        if (!core::screened_head_plan::enabled() || lm_head_.format != wd::Format::bf16) return;
        const core::screened_head::HingeTransform t{hinges_.thresholds[0], hinges_.thresholds[1], hinges_.thresholds[2],
                                                    hinges_.thresholds[3], hinges_.gains[0],      hinges_.gains[1],
                                                    hinges_.gains[2],      hinges_.gains[3]};
        const unsigned group = core::hip_screened_head::pass1_lanes(kHidden, core::screened_head_plan::kMaxPass1Lanes);
        const unsigned lanes = std::min(std::max(group, 1U), max_rows);
        auto screen = std::make_unique<Screen>(reinterpret_cast<const std::uint16_t*>(lm_head_.view.data), vocab_,
                                               kHidden, t, nullptr, 8U, lanes);
        if (!screen->usable()) return;
        HipGreedyRowsReply* host = nullptr;
        check(hipHostMalloc(reinterpret_cast<void**>(&host), sizeof(HipGreedyRowsReply) * lanes, hipHostMallocMapped),
              "screened head replies");
        replies_.reset(host);
        check(hipHostGetDevicePointer(reinterpret_cast<void**>(&reply_device_), host, 0), "screened head replies");
        screen_ = std::move(screen);
    }

    unsigned max_rows_, vocab_ = 0;
    const float* fn_;
    const float* base_;
    const float* scale_;
    const std::uint16_t* gain_;
    Matrix lm_head_;
    core::LinearQuadraticHinges hinges_{};
    Mix* mix_ = nullptr;
    float* partial_ = nullptr;
    float* row_ = nullptr;
    float* logits_ = nullptr;
    ::strix::hip_rot_lut::MatrixView rot_lut_{};                  // rows == 0: the BF16 lm_head
    ::strix::hip_rot_lut::family::DecodeScratch rot_lut_scratch_{};
    std::unique_ptr<Screen> screen_;
    std::unique_ptr<HipGreedyRowsReply, HostFree> replies_;
    HipGreedyRowsReply* reply_device_ = nullptr;
};

using ::strix::core::first_argmax;

} // namespace strix::ernie::device
