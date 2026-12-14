// GLM engine: routed experts on a rot-lut325 bank (glm_rot_lut325_moe.hpp). The only kernel instantiated here is the
// shared integer walk with this family's activation (R15) as its epilogue; staging, the down walk and the launch
// contract are the shared launcher's.
#include "glm/engine/glm_rot_lut325_moe.hpp"

#include "core/hip_rot_lut325_kernels.hpp"
#include "glm/common/glm_math.hpp"
#include "glm/kernels/glm_tier_a.hpp"
#include "ops/glu/glu.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace strix::glm::engine {

namespace {

namespace D = strix::glm::dev;
namespace pair = strix::core::rot_lut325;
namespace gpu = strix::hip_rot_lut325;

inline constexpr unsigned kRows = 8U;                 // rows of one seam call (the engine's row block)
inline constexpr unsigned kPairs = kRows * kTopE;     // (row, expert) pairs of one call

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("glm rot-lut325 moe: ") + what + ": " + hipGetErrorString(e));
}

// R15: the family's SwiGLU (gate clamped from above, up on both sides, declared exponential), as dev::swiglu.
struct R15 {
    __device__ static __forceinline__ float apply(float gate, float up) {
        return strix::ops::glu::swiglu<GlmDeclaredExp, strix::ops::glu::Round::none, strix::ops::glu::Form::mul_recip>(gate, up, kClamp);
    }
};

template <class T>
T* device(std::size_t n) {
    void* p = nullptr;
    ok(hipMalloc(&p, n * sizeof(T)), "workspace");
    return static_cast<T*>(p);
}

class RotLut325Moe final : public MoePath {
public:
    explicit RotLut325Moe(std::shared_ptr<MoePath> incumbent) : inner_(std::move(incumbent)) {
        if (!inner_) throw std::invalid_argument("glm rot-lut325 moe: no incumbent seam");
        const std::size_t inter = kExpertI;  // an upper bound of every rank slice
        x_codes_ = device<std::int8_t>(std::size_t{kRows} * kHidden);
        x_steps_ = device<float>(std::size_t{kRows} * kHidden / pair::kGroup);
        act_ = device<float>(std::size_t{kPairs} * inter);
        a_codes_ = device<std::int8_t>(std::size_t{kPairs} * inter);
        a_steps_ = device<float>(std::size_t{kPairs} * inter / pair::kGroup);
        pair_out_ = device<float>(std::size_t{kPairs} * kHidden);
        shared_gate_ = device<float>(std::size_t{kRows} * inter);
        shared_up_ = device<float>(std::size_t{kRows} * inter);
        shared_act_ = device<float>(std::size_t{kRows} * inter);
        shared_out_ = device<float>(std::size_t{kRows} * kHidden);
        pair_rows_ = device<std::uint32_t>(kPairs);
        std::vector<std::uint32_t> rows(kPairs);
        for (unsigned p = 0; p < kPairs; ++p) rows[p] = p / kTopE;  // pair p of a call reads input row p / 8
        ok(hipMemcpy(pair_rows_, rows.data(), rows.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice), "pair rows");
    }
    ~RotLut325Moe() override {
        for (void* p : {static_cast<void*>(x_codes_), static_cast<void*>(x_steps_), static_cast<void*>(act_),
                        static_cast<void*>(a_codes_), static_cast<void*>(a_steps_), static_cast<void*>(pair_out_),
                        static_cast<void*>(shared_gate_), static_cast<void*>(shared_up_), static_cast<void*>(shared_act_),
                        static_cast<void*>(shared_out_), static_cast<void*>(pair_rows_)})
            (void)hipFree(p);
    }

    void forward(const MoeLayerWeights& w, const CallCtx& c, const float* x, const std::uint32_t* ids, const float* wts,
                 float* y) override {
        if (!w.r325.on()) {
            inner_->forward(w, c, x, ids, wts, y);
            return;
        }
        const auto R = static_cast<unsigned>(c.rows.size());
        const unsigned I = w.r325.inter, P = R * kTopE;
        if (R == 0 || R > kRows) throw std::invalid_argument("glm rot-lut325 moe: 1..8 rows");
        if (c.publish.on() || c.split_cols != 0) throw std::logic_error("glm rot-lut325 moe: the seam does not publish");
        if (I == 0 || I > kExpertI || I % pair::kGroup != 0 || c.lin == nullptr || w.shared.gate.prepared == nullptr)
            throw std::logic_error("glm rot-lut325 moe: layer bank or shared expert not loaded for this seam");
        const pair::Shape wide{I, kHidden, kExperts}, down{kHidden, I, kExperts};
        const std::size_t x_codes = std::size_t{R} * kHidden, a_codes = std::size_t{P} * I;
        hipStream_t s = c.stream;
        // Routed: one input stage per row for its eight experts, gate / up / R15 per pair, then down per pair.
        ok(gpu::stage_a8({R, kHidden, {x, x_codes}, {x_codes_, x_codes}, {x_steps_, x_codes / pair::kGroup}}, s), "input stage");
        const pair::PairList wide_pairs{nullptr, ids, nullptr, R == 1 ? nullptr : pair_rows_, P, P, false};
        const pair::WalkA8Launch gate_up{wide, {{w.r325.gate, wide.bytes()}, {w.r325.up, wide.bytes()}}, R,
                                         {x_codes_, x_codes}, {x_steps_, x_codes / pair::kGroup}, {act_, a_codes}, wide_pairs, 1U};
        ok(pair::device::launch_walk_a8<gpu::Wave32, gpu::Runtime, pair::device::Gated<R15>>(gate_up, s), "gate / up walk");
        ok(gpu::stage_a8({P, I, {act_, a_codes}, {a_codes_, a_codes}, {a_steps_, a_codes / pair::kGroup}}, s), "activation stage");
        const pair::PairList down_pairs{nullptr, ids, nullptr, nullptr, P, P, true};
        ok(gpu::project_a8({down, {{w.r325.down, down.bytes()}, {}}, P, {a_codes_, a_codes}, {a_steps_, a_codes / pair::kGroup},
                            {pair_out_, std::size_t{P} * kHidden}, down_pairs, 1U}, s), "down walk");
        // Shared expert: its EXL3 image, the same calls as the reference seam.
        c.lin->run(w.shared.gate, x, shared_gate_, R, s);
        c.lin->run(w.shared.up, x, shared_up_, R, s);
        D::swiglu(shared_gate_, shared_up_, shared_act_, std::size_t{R} * I, s);
        c.lin->run(w.shared.down, shared_act_, shared_out_, R, s);
        // R16 over the pairs in slot order (ids ascending per row), then + shared.
        D::moe_combine(wts, pair_out_, shared_out_, y, R, s);
    }

    std::uint64_t warm_bytes(const MoeLayerWeights& w) const override { return w.r325.on() ? 0U : inner_->warm_bytes(w); }
    void warm(const MoeLayerWeights& w) override {
        if (!w.r325.on()) inner_->warm(w);
    }
    // Per layer: an intact EXL3 layer keeps the wrapped seam's direct publication and split overlap (forward() delegates
    // it with c.publish / split_cols untouched); a rot-lut325 layer's partial is not published by a kernel (the engine's
    // exchange carries it) until a combine-publish form exists. Both ranks replace the same layers (routed325.tag in
    // the pair vote), so the decision is identical on both ranks.
    bool publishes(const MoeLayerWeights& w) const override { return !w.r325.on() && inner_->publishes(w); }
    bool publishes_split(const MoeLayerWeights& w) const override { return !w.r325.on() && inner_->publishes_split(w); }

private:
    std::shared_ptr<MoePath> inner_;
    std::int8_t *x_codes_ = nullptr, *a_codes_ = nullptr;
    float *x_steps_ = nullptr, *a_steps_ = nullptr, *act_ = nullptr, *pair_out_ = nullptr;
    float *shared_gate_ = nullptr, *shared_up_ = nullptr, *shared_act_ = nullptr, *shared_out_ = nullptr;
    std::uint32_t* pair_rows_ = nullptr;
};

}  // namespace

std::shared_ptr<MoePath> rot_lut325_moe(std::shared_ptr<MoePath> incumbent) {
    return std::make_shared<RotLut325Moe>(std::move(incumbent));
}

}  // namespace strix::glm::engine
