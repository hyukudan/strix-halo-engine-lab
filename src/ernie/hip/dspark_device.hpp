#pragma once
// ERNIE 5.5 Flash Preview DSpark drafter on the device (model adapter on the shared families; rank 1, the rank that holds the
// tapped layers 40/41/42 and the lm_head). The Device of ernie/dspark_forward.hpp (BlockForwardBinding):
//
//   append_context(taps, rows, first)  f = RMS(B(W_feat . concat(a_0, a_1, a_2)), w_feat) per committed row (FP8 feature
//                                      projection on the shared row sweep), then per block i the key/value row
//                                      c_i = RMS(B(W_kv_i f), w_kv_i) with the draft RoPE at the row's true position into
//                                      the block's own cache (AttentionLayer::context_rows).
//   run_block(ids, anchor)             embeddings of [anchor, 1024 x 6] on four streams, three decoders (ResidualSite ->
//                                      AttentionLayer::block_rows bidirectional over context + block -> ResidualSite ->
//                                      FfnLayer, all under "model.mtp.I."), the mtp head closure (hc_head_*, model.mtp.norm)
//                                      and the shared lm_head: the base logits z_j of the seven rows, once.
//   select(row, prev)                  b = markov_w2 . markov_w1[:, prev]; scores = z_row + b; MultiMax (shared hinges) once;
//                                      the first maximum. Markov rows are read in order by the binding (prev = last pick).
//
// Every operator is a shared family call (dense row sweep, hc_core, ops/norm, row_transforms, the ERNIE attention / FFN
// classes bound to the drafter's tensors); no kernel body lives here. The embedding rows of the target live on rank 0: the
// caller provides them (Embedder), the draft path asks for the anchor's row and reuses the constant noise row.
#include "ernie/hip/attention_device.hpp"
#include "ernie/hip/block_device.hpp"
#include "ernie/hip/ffn_device.hpp"
#include "strix/ernie/draft.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix::ernie::device {

class DsparkDevice {
public:
    static constexpr unsigned kBlock = dspark_declaration.block, kLayers = dspark_declaration.layers;
    static constexpr unsigned kRank = model::narrow<unsigned>(draft_data::drafter::rank);
    static constexpr unsigned kTapWidth = static_cast<unsigned>(dspark_taps.size()) * kHidden, kContextChunk = 64U;
    // Fills row[0..4096) with the BF16 embedding row of the token (already BF16-valued floats).
    using Embedder = std::function<void(std::uint32_t id, std::span<float> row)>;

    DsparkDevice(Weights& w, Embedder embed, unsigned positions, std::uint32_t fill_token, hipStream_t stream)
        : embed_(std::move(embed)), fill_token_(fill_token), s_(stream),
          proj_(&w.matrix("model.mtp.feature_projection.weight")), feature_gain_(gain_bits(w, "model.mtp.feature_norm.weight")),
          head_fn_(fn_rows(w, "model.mtp.mhc_contract.hc_head_fn", kStreams)),
          head_base_(w.vector("model.mtp.mhc_contract.hc_head_base", kStreams)),
          head_scale_(w.vector("model.mtp.mhc_contract.hc_head_scale", 1)), head_gain_(gain_bits(w, "model.mtp.norm.weight")),
          lm_head_(&w.matrix("lm_head.weight")), w2_(&w.matrix("model.mtp.markov_head.markov_w2.weight")), site_scratch_(w, kBlock), ffn_scratch_(kBlock) {
        for (unsigned i = 0; i < kLayers; ++i) {
            const std::string p = "model.mtp." + std::to_string(i) + ".";
            sites_.push_back(std::make_unique<ResidualSite>(w, p + "self_attention_hyper_connection.", p + "input_layernorm.weight", site_scratch_));
            sites_.push_back(std::make_unique<ResidualSite>(w, p + "mlp_hyper_connection.", p + "post_attention_layernorm.weight", site_scratch_));
            ffn_.push_back(std::make_unique<FfnLayer>(w, p, true, ffn_scratch_));
            // layer 1 selects the HCA shape; the tensors are the drafter block's, RoPE is plain interleaved at theta 8M;
            // no compressor: the key list is the sliding window alone (dspark_declaration kv = own_ring of the window)
            attention_.push_back(std::make_unique<AttentionLayer>(w, 1U, positions, p, 8.0e6, nullptr,
                                                                  AttentionLayer::History::window_only));
        }
        w.host().read("model.lm_head.multimax_ranges", hinges_.thresholds);
        w.host().read("model.lm_head.multimax_ts", hinges_.gains);
        vocab_ = lm_head_->view.outputs;
        if (w2_->view.outputs != vocab_ || w2_->view.inputs != kRank) throw std::runtime_error("ERNIE dspark: markov_w2 shape");
        // markov_w1 [256][vocab] -> [vocab][256]: the column of a token becomes a contiguous row (load-time data)
        const auto w1 = w.host_values("model.mtp.markov_head.markov_w1.weight", std::size_t{kRank} * vocab_);
        w1t_.resize(w1.size());
        for (unsigned r = 0; r < kRank; ++r)
            for (std::size_t v = 0; v < vocab_; ++v) w1t_[v * kRank + r] = w1[std::size_t{r} * vocab_ + v];
        fp_mix_ = static_cast<Mix*>(w.allocate(sizeof(Mix) * kBlock));
        fp_partial_ = static_cast<float*>(w.allocate(sizeof(float) * hcc::mix_partial_floats<kHeadSpec>(kBlock, kHidden)));
        streams_ = dev<float>(std::size_t{kBlock} * kFlat);
        next_ = dev<float>(std::size_t{kBlock} * kFlat);
        x_ = dev<float>(std::size_t{kBlock} * kHidden);
        branch_ = dev<float>(std::size_t{kBlock} * kHidden);
        collapsed_ = dev<float>(std::size_t{kBlock} * kHidden);
        row_ = dev<float>(std::size_t{kBlock} * kHidden);
        logits_ = dev<float>(std::size_t{kBlock} * vocab_);
        bias_ = dev<float>(vocab_);
        scores_ = dev<float>(vocab_);
        e_ = dev<float>(kRank);
        f_in_ = dev<float>(std::size_t{kContextChunk} * kTapWidth);
        f_ = dev<float>(std::size_t{kContextChunk} * kHidden);
        f_norm_ = dev<float>(std::size_t{kContextChunk} * kHidden);
        stage_.resize(std::size_t{kBlock} * kFlat);
        host_scores_.resize(vocab_);
    }
    DsparkDevice(const DsparkDevice&) = delete;
    DsparkDevice& operator=(const DsparkDevice&) = delete;
    ~DsparkDevice() {
        for (void* p : owned_) (void)hipFree(p);
    }

    [[nodiscard]] std::size_t device_bytes() const {
        std::size_t bytes = bytes_;
        for (const auto& a : attention_) bytes += a->device_bytes();
        for (const auto& f : ffn_) bytes += f->device_bytes();
        bytes += ffn_scratch_.bytes();
        return bytes;
    }
    [[nodiscard]] unsigned vocab() const { return vocab_; }

    void append_context(std::span<const float> taps, unsigned rows, unsigned first) {
        for (unsigned done = 0; done < rows;) {
            const unsigned n = std::min(kContextChunk, rows - done);
            check(hipMemcpyAsync(f_in_, taps.data() + std::size_t{done} * kTapWidth, std::size_t{n} * kTapWidth * sizeof(float),
                                 hipMemcpyHostToDevice, s_), "dspark taps upload");
            check(linear<true>(*proj_, f_in_, f_, n, s_), "dspark feature projection");
            const norm::Bf16RmsRows rms{f_, feature_gain_, f_norm_, n, kHidden, kHidden, kHidden};
            check(norm::enqueue_rms_bf16_rows(rms, kHcEps, norm::RmsRowsReduction::parallel, s_), "dspark feature norm");
            for (auto& a : attention_) check(a->context_rows(f_norm_, n, first + done, s_), "dspark context rows");
            done += n;
        }
        check(hipStreamSynchronize(s_), "dspark context sync");  // the host taps may be reused by the caller
    }

    void run_block(std::span<const std::uint32_t> ids, unsigned anchor) {
        if (ids.size() != kBlock) throw std::invalid_argument("ERNIE dspark: block rows");
        for (unsigned r = 0; r < kBlock; ++r) {
            const auto row = std::span(stage_).subspan(std::size_t{r} * kFlat, kFlat);
            if (r > 0U && ids[r] == fill_token_) std::copy_n(fill_row().begin(), kHidden, row.begin());
            else embed_(ids[r], row.first(kHidden));
            for (unsigned st = 1; st < kStreams; ++st)
                std::copy_n(row.begin(), kHidden, row.begin() + std::ptrdiff_t{st} * kHidden);
        }
        check(hipMemcpyAsync(streams_, stage_.data(), stage_.size() * sizeof(float), hipMemcpyHostToDevice, s_), "dspark embed upload");
        for (unsigned i = 0; i < kLayers; ++i) {
            const auto& att = *sites_[2U * i];
            check(att.collapse(streams_, kBlock, x_, s_), "dspark attention collapse");
            check(attention_[i]->block_rows(x_, kBlock, anchor, branch_, s_), "dspark attention");
            check(att.expand(branch_, streams_, kBlock, next_, s_), "dspark attention expand");
            const auto& mlp = *sites_[2U * i + 1U];
            check(mlp.collapse(next_, kBlock, x_, s_), "dspark ffn collapse");
            check(ffn_[i]->rows(x_, kBlock, branch_, s_), "dspark ffn");
            check(mlp.expand(branch_, next_, kBlock, streams_, s_), "dspark ffn expand");
        }
        // the head closure of the Head class with the drafter's parameters, without the hinges (they follow the Markov sum)
        const norm::Bf16RmsRows rms{collapsed_, head_gain_, row_, kBlock, kHidden, kHidden, kHidden};
        check(hcc::enqueue_mixes<kHeadSpec>(streams_, head_fn_, head_base_, head_scale_, kBlock, kHidden, 0U, kHcEps, kHcEps,
                                            fp_mix_, fp_partial_, s_), "dspark head mixes");
        check(hcc::enqueue_collapse<kHeadSpec>(streams_, fp_mix_, kBlock, kHidden, collapsed_, s_), "dspark head collapse");
        check(norm::enqueue_rms_bf16_rows(rms, kHcEps, norm::RmsRowsReduction::serial_reference, s_), "dspark head norm");
        check(linear<true>(*lm_head_, row_, logits_, kBlock, s_), "dspark lm_head");
    }

    std::uint32_t select(unsigned row, std::uint32_t prev) {
        if (row >= kBlock || prev >= vocab_) throw std::invalid_argument("ERNIE dspark: select arguments");
        check(hipMemcpyAsync(e_, w1t_.data() + std::size_t{prev} * kRank, kRank * sizeof(float), hipMemcpyHostToDevice, s_),
              "dspark markov row");
        check(linear<true>(*w2_, e_, bias_, 1U, s_), "dspark markov projection");
        check(core::row_transforms::elements(vocab_, core::row_transforms::Add{logits_ + std::size_t{row} * vocab_, bias_, scores_}, s_),
              "dspark markov sum");
        check(core::enqueue_logit_hinges(1U, vocab_, scores_, hinges_, true, s_), "dspark multimax");
        check(hipMemcpyAsync(host_scores_.data(), scores_, host_scores_.size() * sizeof(float), hipMemcpyDeviceToHost, s_),
              "dspark scores download");
        check(hipStreamSynchronize(s_), "dspark select sync");
        return first_argmax(host_scores_);
    }

private:
    using Mix = hcc::MixRow<kHeadSpec>;
    template <class T> T* dev(std::size_t count) {
        void* p = nullptr;
        check(hipMalloc(&p, count * sizeof(T)), "dspark scratch");
        owned_.push_back(p);
        bytes_ += count * sizeof(T);
        return static_cast<T*>(p);
    }
    const std::vector<float>& fill_row() {
        if (fill_.empty()) {
            fill_.resize(kHidden);
            embed_(fill_token_, fill_);
        }
        return fill_;
    }

    Embedder embed_;
    std::uint32_t fill_token_;
    hipStream_t s_;
    const Matrix* proj_;
    const std::uint16_t* feature_gain_;
    const float *head_fn_, *head_base_, *head_scale_;
    const std::uint16_t* head_gain_;
    const Matrix* lm_head_;
    const Matrix* w2_;
    SiteScratch site_scratch_;  // shared by the sites of the drafter's layers
    FfnScratch ffn_scratch_;    // shared by its FFNs
    std::vector<std::unique_ptr<ResidualSite>> sites_;
    std::vector<std::unique_ptr<AttentionLayer>> attention_;
    std::vector<std::unique_ptr<FfnLayer>> ffn_;
    core::LinearQuadraticHinges hinges_{};
    unsigned vocab_ = 0;
    std::vector<float> w1t_, stage_, host_scores_, fill_;
    Mix* fp_mix_ = nullptr;
    float* fp_partial_ = nullptr;
    float *streams_ = nullptr, *next_ = nullptr, *x_ = nullptr, *branch_ = nullptr, *collapsed_ = nullptr, *row_ = nullptr,
          *logits_ = nullptr, *bias_ = nullptr, *scores_ = nullptr, *e_ = nullptr, *f_in_ = nullptr, *f_ = nullptr, *f_norm_ = nullptr;
    std::vector<void*> owned_;
    std::size_t bytes_ = 0;
};

} // namespace strix::ernie::device
