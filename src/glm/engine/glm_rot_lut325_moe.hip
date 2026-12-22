// GLM engine: routed experts on a rot-lut325 bank (glm_rot_lut325_moe.hpp). The only kernel instantiated here is the
// shared integer walk (decode walk_a8 and bit-exact WMMA iu8 prefill) with this family's activation (R15) as its
// epilogue; staging, compact route planning, the down walk, combine_pairs and the launch contract are all shared.
#include "glm/engine/glm_rot_lut325_moe.hpp"

#include "core/hip_rot_lut325_kernels.hpp"
#include "glm/common/glm_math.hpp"
#include "glm/kernels/glm_tier_a.hpp"
#include "moe_core/compact_route_plan.hpp"
#include "ops/glu/glu.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::glm::engine {

namespace {

namespace D = strix::glm::dev;
namespace pair = strix::core::rot_lut325;
namespace gpu = strix::hip_rot_lut325;
namespace compact = strix::moe_core::expert_batch_decode;

inline constexpr unsigned kInitialRows = 8U;         // initial decode/verify workspace capacity
inline constexpr unsigned kWideTileRows = 512U;      // grouped wide-tile prefill block (matches kRotLutPrefillRows)
inline constexpr unsigned kWmmaRowThreshold = 16U;   // R >= 16 uses bit-exact WMMA iu8 tiled prefill (kWmmaChunk = 32)

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("glm rot-lut325 moe: ") + what + ": " + hipGetErrorString(e));
}

// R15: the family's SwiGLU (gate clamped from above, up on both sides, declared exponential), as dev::swiglu.
struct R15 {
    __device__ static __forceinline__ float apply(float gate, float up) {
        return strix::ops::glu::swiglu<GlmDeclaredExp, strix::ops::glu::Round::none, strix::ops::glu::Form::mul_recip>(gate, up, kClamp);
    }
};

// The device allocations of one object, released together. A constructor that throws after some of them (a failed
// allocation, a failed upload) releases those it made: the owner is a complete member by then.
class Workspace {
public:
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    Workspace(Workspace&& other) noexcept : blocks_(std::move(other.blocks_)) { other.blocks_.clear(); }
    Workspace& operator=(Workspace&& other) noexcept {
        if (this != &other) {
            release();
            blocks_ = std::move(other.blocks_);
            other.blocks_.clear();
        }
        return *this;
    }
    ~Workspace() { release(); }
    void release() noexcept {
        for (void* p : blocks_) (void)hipFree(p);
        blocks_.clear();
    }
    template <class T>
    T* device(std::size_t n) {
        blocks_.reserve(blocks_.size() + 1U);  // before the allocation: recording it cannot throw
        void* p = nullptr;
        ok(hipMalloc(&p, n * sizeof(T)), "workspace");
        blocks_.push_back(p);
        return static_cast<T*>(p);
    }

private:
    std::vector<void*> blocks_;
};

class RotLut325Moe final : public MoePath {
public:
    explicit RotLut325Moe(std::shared_ptr<MoePath> incumbent) : inner_(std::move(incumbent)) {
        if (!inner_) throw std::invalid_argument("glm rot-lut325 moe: no incumbent seam");
        allocate_workspace(kInitialRows, kExpertI);
    }
    void forward(const MoeLayerWeights& w, const CallCtx& c, const float* x, const std::uint32_t* ids, const float* wts,
                 float* y) override {
        if (!w.r325.on()) {
            inner_->forward(w, c, x, ids, wts, y);
            return;
        }
        const auto total_rows = static_cast<unsigned>(c.rows.size());
        const unsigned I = w.r325.inter;
        if (total_rows == 0U) throw std::invalid_argument("glm rot-lut325 moe: empty row range");
        if (c.publish.on() || c.split_cols != 0) throw std::logic_error("glm rot-lut325 moe: the seam does not publish");
        if (I == 0 || I > kExpertI || I % pair::kGroup != 0 || c.lin == nullptr || w.shared.gate.prepared == nullptr)
            throw std::logic_error("glm rot-lut325 moe: layer bank or shared expert not loaded for this seam");

        const unsigned tile_cap = std::min(total_rows, kWideTileRows);
        ensure_capacity(tile_cap, I, c.stream);

        for (unsigned row0 = 0U; row0 < total_rows; row0 += kWideTileRows) {
            const unsigned R = std::min(kWideTileRows, total_rows - row0);
            forward_tile(w, c, x + std::size_t{row0} * kHidden, ids + std::size_t{row0} * kTopE,
                         wts + std::size_t{row0} * kTopE, y + std::size_t{row0} * kHidden, R, I);
        }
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
    std::uint64_t workspace_generation() const noexcept override { return ws_gen_ + inner_->workspace_generation(); }

private:
    static std::size_t max_plan_groups(unsigned max_rows) noexcept {
        const std::size_t max_pairs = std::size_t{max_rows} * kTopE;
        return std::min(max_pairs, std::size_t{kExperts} + max_pairs / pair::kWmmaChunk) + 1U;
    }

    void allocate_workspace(unsigned rows, unsigned inter) {
        Workspace next;
        const std::size_t pairs = std::size_t{rows} * kTopE;
        const std::size_t groups_cap = max_plan_groups(rows);
        auto* xc = next.device<std::int8_t>(std::size_t{rows} * kHidden);
        auto* xs = next.device<float>(std::size_t{rows} * kHidden / pair::kGroup);
        auto* ac = next.device<float>(pairs * inter);
        auto* a8 = next.device<std::int8_t>(pairs * inter);
        auto* as = next.device<float>(pairs * inter / pair::kGroup);
        auto* po = next.device<float>(pairs * kHidden);
        auto* sg = next.device<float>(std::size_t{rows} * inter);
        auto* su = next.device<float>(std::size_t{rows} * inter);
        auto* sa = next.device<float>(std::size_t{rows} * inter);
        auto* so = next.device<float>(std::size_t{rows} * kHidden);
        auto* pc = next.device<std::uint32_t>(1U);
        auto* pe = next.device<std::uint32_t>(groups_cap);
        auto* pb = next.device<std::uint32_t>(groups_cap + 1U);
        auto* pr = next.device<std::uint32_t>(pairs);
        auto* pi = next.device<std::uint32_t>(pairs);
        owned_ = std::move(next);
        ++ws_gen_;
        cap_rows_ = rows;
        cap_inter_ = inter;
        x_codes_ = xc;
        x_steps_ = xs;
        act_ = ac;
        a_codes_ = a8;
        a_steps_ = as;
        pair_out_ = po;
        shared_gate_ = sg;
        shared_up_ = su;
        shared_act_ = sa;
        shared_out_ = so;
        plan_count_ = pc;
        plan_experts_ = pe;
        plan_begins_ = pb;
        plan_rows_ = pr;
        plan_inverse_ = pi;
    }

    void ensure_capacity(unsigned rows, unsigned inter, hipStream_t s) {
        if (rows <= cap_rows_ && inter <= cap_inter_) return;
        ok(hipStreamSynchronize(s), "workspace growth sync");
        allocate_workspace(std::max(rows, cap_rows_), std::max(inter, cap_inter_));
    }

    void forward_tile(const MoeLayerWeights& w, const CallCtx& c, const float* x, const std::uint32_t* ids,
                      const float* wts, float* y, unsigned R, unsigned I) {
        const unsigned P = R * kTopE;
        const pair::Shape wide{I, kHidden, kExperts}, down{kHidden, I, kExperts};
        const std::size_t x_codes = std::size_t{R} * kHidden, a_codes = std::size_t{P} * I;
        hipStream_t s = c.stream;

        ok(gpu::stage_a8({R, kHidden, {x, x_codes}, {x_codes_, x_codes}, {x_steps_, x_codes / pair::kGroup}}, s),
           "input stage");

        if (R == 1U) {
            // Single-row decode: 8 distinct experts, direct Chunk=1 walk avoids compact-plan launch overhead.
            const pair::PairList wide_pairs{nullptr, ids, nullptr, nullptr, P, P, false};
            const pair::WalkA8Launch gate_up{wide, {{w.r325.gate, wide.bytes()}, {w.r325.up, wide.bytes()}}, R,
                                             {x_codes_, x_codes}, {x_steps_, x_codes / pair::kGroup}, {act_, a_codes},
                                             wide_pairs, 1U};
            ok(pair::device::launch_walk_a8<gpu::Wave32, gpu::Runtime, pair::device::Gated<R15>>(gate_up, s),
               "gate / up walk");
            ok(gpu::stage_a8({P, I, {act_, a_codes}, {a_codes_, a_codes}, {a_steps_, a_codes / pair::kGroup}}, s),
               "activation stage");
            const pair::PairList down_pairs{nullptr, ids, nullptr, nullptr, P, P, true};
            ok(gpu::project_a8({down, {{w.r325.down, down.bytes()}, {}}, P, {a_codes_, a_codes},
                                {a_steps_, a_codes / pair::kGroup}, {pair_out_, std::size_t{P} * kHidden},
                                down_pairs, 1U},
                               s),
               "down walk");
            c.lin->run(w.shared.gate, x, shared_gate_, R, s);
            c.lin->run(w.shared.up, x, shared_up_, R, s);
            D::swiglu(shared_gate_, shared_up_, shared_act_, std::size_t{R} * I, s);
            c.lin->run(w.shared.down, shared_act_, shared_out_, R, s);
            D::moe_combine(wts, pair_out_, shared_out_, y, R, s);
            return;
        }

        // R >= 2 (verify, cohort, wide-tile prefill): group assignments by expert on the device using the shared
        // compact route plan, and dispatch bit-exact WMMA iu8 tiled prefill (chunk = 32) once R >= 16 (chunk = 4
        // for small grouped windows). Shared expert runs once for the entire tile via LinearRunner (GEMM for R > 8).
        const bool use_wmma = R >= kWmmaRowThreshold;
        const unsigned tile_rows = use_wmma ? pair::kWmmaChunk : 0U;
        const unsigned max_groups =
            use_wmma ? std::min(P, kExperts + P / pair::kWmmaChunk) : std::min(P, kExperts);
        const unsigned chunk = use_wmma ? pair::kWmmaChunk : 4U;

        const compact::CompactRoutes routes{ids, nullptr, P, kTopE, 0U, kExperts};
        const compact::CompactOutput plan{plan_count_, plan_experts_, plan_begins_, plan_rows_, nullptr,
                                          plan_inverse_, nullptr, nullptr, 0U, tile_rows, false};
        ok(compact::enqueue_compact<kExperts, kExperts>(routes, plan, s), "compact route plan");

        const pair::PairList wide_pairs{plan_count_, plan_experts_, plan_begins_, plan_rows_, max_groups, P, false};
        const pair::WalkA8Launch gate_up{wide, {{w.r325.gate, wide.bytes()}, {w.r325.up, wide.bytes()}}, R,
                                         {x_codes_, x_codes}, {x_steps_, x_codes / pair::kGroup}, {act_, a_codes},
                                         wide_pairs, chunk};
        ok(pair::device::launch_walk_a8<gpu::Wave32, gpu::Runtime, pair::device::Gated<R15>>(gate_up, s),
           "gate / up grouped walk");
        ok(gpu::stage_a8({P, I, {act_, a_codes}, {a_codes_, a_codes}, {a_steps_, a_codes / pair::kGroup}}, s),
           "activation stage");
        const pair::PairList down_pairs{plan_count_, plan_experts_, plan_begins_, nullptr, max_groups, P, true};
        ok(gpu::project_a8({down, {{w.r325.down, down.bytes()}, {}}, P, {a_codes_, a_codes},
                            {a_steps_, a_codes / pair::kGroup}, {pair_out_, std::size_t{P} * kHidden}, down_pairs,
                            chunk},
                           s),
           "down grouped walk");

        // Shared expert: during decode keep tiles <= 8 rows so LinearRunner stays on strix_gemv
        // (matching single-request decode arithmetic); prefill runs the full tile at once.
        if (c.decode && R > kInitialRows) {
            for (unsigned r0 = 0U; r0 < R; r0 += kInitialRows) {
                const unsigned n = std::min(kInitialRows, R - r0);
                const std::size_t h_off = std::size_t{r0} * kHidden;
                const std::size_t i_off = std::size_t{r0} * I;
                c.lin->run(w.shared.gate, x + h_off, shared_gate_ + i_off, n, s);
                c.lin->run(w.shared.up, x + h_off, shared_up_ + i_off, n, s);
                D::swiglu(shared_gate_ + i_off, shared_up_ + i_off, shared_act_ + i_off, std::size_t{n} * I, s);
                c.lin->run(w.shared.down, shared_act_ + i_off, shared_out_ + h_off, n, s);
            }
        } else {
            c.lin->run(w.shared.gate, x, shared_gate_, R, s);
            c.lin->run(w.shared.up, x, shared_up_, R, s);
            D::swiglu(shared_gate_, shared_up_, shared_act_, std::size_t{R} * I, s);
            c.lin->run(w.shared.down, shared_act_, shared_out_, R, s);
        }

        // Exact R16 slot-ordered FMA fold using inverse + shared_out_ (bitwise identical to R == 1 decode).
        ok(gpu::combine_pairs({R, kTopE, kHidden, {pair_out_, std::size_t{P} * kHidden}, {wts, P}, plan_inverse_,
                               {y, std::size_t{R} * kHidden}, shared_out_},
                              s),
           "grouped combine");
    }

    std::shared_ptr<MoePath> inner_;
    Workspace owned_;  // owns every pointer below
    unsigned cap_rows_ = 0U, cap_inter_ = 0U;
    std::uint64_t ws_gen_ = 0U;
    std::int8_t *x_codes_ = nullptr, *a_codes_ = nullptr;
    float *x_steps_ = nullptr, *a_steps_ = nullptr, *act_ = nullptr, *pair_out_ = nullptr;
    float *shared_gate_ = nullptr, *shared_up_ = nullptr, *shared_act_ = nullptr, *shared_out_ = nullptr;
    std::uint32_t *plan_count_ = nullptr, *plan_experts_ = nullptr, *plan_begins_ = nullptr;
    std::uint32_t *plan_rows_ = nullptr, *plan_inverse_ = nullptr;
};

}  // namespace

std::shared_ptr<MoePath> rot_lut325_moe(std::shared_ptr<MoePath> incumbent) {
    return std::make_shared<RotLut325Moe>(std::move(incumbent));
}

}  // namespace strix::glm::engine
