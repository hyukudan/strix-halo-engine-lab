// Hy4 HIP model views (moved verbatim from hy4_hip_forward.hip): the hc specs, the RMSNorm traits, the sparse MLA flash
// policies and the indexer views (pool / score scan / select) over the shared cores. Textually included INSIDE the
// anonymous namespace of strix::hy4::hipbind by the production forward and by the TOML spec binders
// (src/exec/hip_binders_hy4.hip), so both bind the same kernels with the same template arguments. The includer
// provides the namespace aliases hcs, mla, gi and the includes of hy4_hip_forward.hip.

constexpr hcs::Spec kSub = preset::hc_spec(hcs::Site::sublayer);
constexpr hcs::Spec kHead = preset::hc_spec(hcs::Site::head);

// RMSNorm of this model: the BF16 module's double rounding (ops/norm OutputForm::bf16_double), F32 weights, the declared
// square root: the shared preset.
using NormTraits = strix::ops::norm::DeclaredF32Traits<strix::ops::norm::OutputForm::bf16_double>;

// Decode FFN input group (STRIX_DECODE_FUSE, default on; 0 = the separate launches): the Q8_0 Linears that read xn in ONE
// q8_rows launch, the shared GLU projection group (ops/glu/q8_rows_glu_pair.hpp): MoE layers latent down -> z plus the
// shared expert gate / up -> act = swiglu; the dense layer gate / up -> act. Bits unchanged (bf16 Linear store, DeclaredExp,
// no clamp: the separate stores and swiglu launch it replaces), 3 (dense layer: 2) launches fewer.

// Sparse MLA flash policies (strix/hy4/presets.hpp dsa / swa): 32 heads per group.
struct DsaSpec {
    static constexpr unsigned kHeads = 32U, kLat = 512U, kRope = 64U, kGroups = 1U;
    static constexpr float kScale = 0.0625F;  // (192 + 64)^-1/2, exact
    static constexpr strix::attn::mla::Select kSelect = strix::attn::mla::Select::List;
    static constexpr bool kSink = true;
};
struct SwaSpec {
    static constexpr unsigned kHeads = 32U, kLat = 512U, kRope = 64U, kGroups = 2U;  // 64 heads = 2 groups of 32
    static constexpr float kScale = 0.0625F;
    static constexpr strix::attn::mla::Select kSelect = strix::attn::mla::Select::Window;
    static constexpr bool kSink = true;
};
// Tensor-parallel share of an indexed layer (Forward::enable_tp): 16 of the 32 heads per rank, one M tile of the same
// kernel (H = 16 is a declared tile, sparse_flash_wmma.hpp Geometry). A sliding layer's share is one of SwaSpec's two
// groups: SwaPolicy itself over one row (grid 1) with the group's qt / sinks / out offsets. Verify rows under TP hold a
// rank's share tight per row ([R][16 or 32 heads][row]): DsaHalfSpec / SwaHalfSpec (one group per token) run the rows
// of a layer in ONE launch, row = token (sparse_flash_mla.hpp LatentPolicy), the same work-group per row.
struct DsaHalfSpec : DsaSpec {
    static constexpr unsigned kHeads = 16U;
};
struct SwaHalfSpec : SwaSpec {
    static constexpr unsigned kGroups = 1U;
};
using DsaPolicy = mla::LatentPolicy<DsaSpec>;
using DsaDraftPolicy = mla::SharedPrefixPolicy<DsaSpec>;
using DsaHalfPolicy = mla::LatentPolicy<DsaHalfSpec>;
using SwaPolicy = mla::LatentPolicy<SwaSpec>;
using SwaHalfPolicy = mla::LatentPolicy<SwaHalfSpec>;
static_assert(DsaSpec::kHeads * DsaSpec::kGroups == preset::dsa().g.heads);
static_assert(SwaSpec::kHeads * SwaSpec::kGroups == preset::swa().g.heads);
// Expanded-MHA prompt form of a sliding layer (pf_mha, FAST): per head K = [k_nope 192 | the shared rope key 64] and V 256,
// expanded per window from the latent by one K = 512 GEMM each, on the shared dense flash core (sink, row-major V and
// MLA rope-key traits). 512 MAC per key per head instead of the absorbed 576 + 512. D = qk 256 = v_head 256.
struct SwaMhaPolicy {
    struct Args {
        const float* q;               // [rows][heads][256] FP32: q_nope | roped q tail
        const std::uint16_t* k;       // [pos - keys.begin][heads][192] bf16 (expanded k_nope)
        const std::uint16_t* v;       // [pos - keys.begin][heads][256] bf16 (expanded v)
        const std::uint16_t* latent;  // the layer's latent ring [ring][576] bf16: rope key = row (pos & mask) + 512
        const float* sinks;           // [heads]
        float* out;                   // [rows][heads][256]
        unsigned* failure;
        unsigned rows, p0, window, mask;
        strix::attn::cache_rows::Window keys;
    };
    static constexpr unsigned kHeads = SwaSpec::kHeads * SwaSpec::kGroups, kNope = 192U, kRope = SwaSpec::kRope, kLat = SwaSpec::kLat;
    static constexpr unsigned kDim = kNope + kRope;
    using Shape = strix::attn_core::dense::Shape<kDim, 1U, 2U, 64U>;  // MHA: one head x 64 positions per work-group
    static constexpr float kScaleLog2 = SwaSpec::kScale * 1.4426950408889634F;
    static constexpr strix::attn_core::tile::Operand kOp = strix::attn_core::tile::Operand::bf16;
    static constexpr bool kValueRows = true;
    __device__ static bool valid(const Args& a) { return a.q && a.k && a.v && a.latent && a.sinks && a.out && a.window && a.p0 >= a.keys.live; }
    __host__ __device__ static unsigned rows(const Args& a) { return a.rows; }
    __device__ static unsigned position(const Args& a) { return a.p0; }
    __device__ static unsigned window(const Args& a) { return a.window; }
    __device__ static const float* query(const Args& a, unsigned row, unsigned h) { return a.q + (std::size_t{row} * kHeads + h) * kDim; }
    __device__ static float* out(const Args& a, unsigned row, unsigned h) { return a.out + (std::size_t{row} * kHeads + h) * kDim; }
    __device__ static const std::uint16_t* key(const Args& a, unsigned p, unsigned h) { return a.k + (std::size_t{p - a.keys.begin} * kHeads + h) * kNope; }
    __device__ static const std::uint16_t* rope_key(const Args& a, unsigned p) {
        return a.latent + std::size_t{a.keys.readable(p) & a.mask} * (kLat + kRope) + kLat;
    }
    __device__ static const std::uint16_t* value(const Args& a, unsigned p, unsigned h) { return a.v + (std::size_t{p - a.keys.begin} * kHeads + h) * kDim; }
    __device__ static float sink(const Args& a, unsigned, unsigned h) { return a.sinks[h]; }
    __device__ static unsigned* failure(const Args& a) { return a.failure; }
};

// ---- indexer views (data over the shared pool / score scan / select cores) -------------------------------------
namespace gpl = strix::attn::group_pool;  // gi = strix::attn::group_indexer (hy4_hip_plan.hpp)
constexpr unsigned kIdxDim = preset::indexer.head_dim, kIdxHeads = preset::indexer.heads, kIdxRatio = preset::indexer.ratio;

// Pooling weights of one indexed layer (Pooling::GatedSoftmaxApe): the pack's Q8_0 value / gate [128][128] (out, in)
// decoded exactly per element by the shared GGUF element decode; ape [ratio][128] and norm [128] F32.
struct Q8Ape {
    const std::uint8_t* wv;
    const std::uint8_t* wg;
    const float* ape_w;
    const float* norm_w;
    float eps_v;
    __device__ static float q8(const std::uint8_t* w, unsigned o, unsigned i) {
        return strix::hip_ggml::block_element<strix::hip_ggml::type_q8_0>(
            w + (static_cast<std::size_t>(o) * (kIdxDim / 32U) + i / 32U) * 34U, i % 32U);
    }
    __device__ float v(unsigned o, unsigned i) const { return q8(wv, o, i); }
    __device__ float g(unsigned o, unsigned i) const { return q8(wg, o, i); }
    __device__ float ape(unsigned j, unsigned o) const { return ape_w[static_cast<std::size_t>(j) * kIdxDim + o]; }
    __device__ float norm(unsigned o) const { return norm_w[o]; }
    __device__ float eps() const { return eps_v; }
};
// The same pooling weights stored BF16 (the next-token block's indexer): value / gate [128][128] (out, in), exact values.
struct Bf16Ape {
    const std::uint16_t* wv;
    const std::uint16_t* wg;
    const float* ape_w;
    const float* norm_w;
    float eps_v;
    __device__ float v(unsigned o, unsigned i) const { return gpl::bf16_value(wv[static_cast<std::size_t>(o) * kIdxDim + i]); }
    __device__ float g(unsigned o, unsigned i) const { return gpl::bf16_value(wg[static_cast<std::size_t>(o) * kIdxDim + i]); }
    __device__ float ape(unsigned j, unsigned o) const { return ape_w[static_cast<std::size_t>(j) * kIdxDim + o]; }
    __device__ float norm(unsigned o) const { return norm_w[o]; }
    __device__ float eps() const { return eps_v; }
};

// Block b pools group *first + b from the token-key ring; out [b][128] = the bf16-valued pooled key before RoPE.
// W: the pooling weights' storage (Q8Ape / Bf16Ape), a trait of the one shared pool kernel.
template <class W>
struct PoolViewOf {
    static constexpr unsigned kRatio = kIdxRatio, kDim = kIdxDim;
    const std::uint16_t* ring;   // token keys bf16 [ring_rows][128], slot = position % ring_rows
    unsigned ring_rows;
    const std::uint32_t* first;  // device: first group of the launch
    W w;
    float* out;
    __device__ bool live(unsigned) const { return true; }
    __device__ unsigned group(unsigned b) const { return *first + b; }
    __device__ float key(unsigned g, unsigned j, unsigned i) const {
        return gpl::bf16_value(ring[static_cast<std::size_t>((g * kRatio + j) % ring_rows) * kDim + i]);
    }
    __device__ const W& weights() const { return w; }
    __device__ float exp(float x) const { return strix::ds41::declared_exp(x); }
    __device__ void store(unsigned g, unsigned lane, const float* o) const {
        out[static_cast<std::size_t>(g - *first) * kDim + lane] = o[lane];
    }
};
using PoolView = PoolViewOf<Q8Ape>;

// Score scan rows: the layer's group-key cache (bf16, rotated) and each row's query slot (visible groups = t / 4).
struct ScanRows {
    const std::uint16_t* keys;
    const std::uint32_t* tpos;
};
struct ScanView {
    using Rows = ScanRows;
    using Key = std::uint16_t;
    static constexpr unsigned kHeads = kIdxHeads, kDim = kIdxDim;
    __device__ static const Key* keys(const Rows& d, unsigned) { return d.keys; }
    __device__ static unsigned pools(const Rows& d, unsigned r) { return gi::visible_groups(preset::indexer, d.tpos[r]); }
    __device__ static float weight(float raw) { return raw * __builtin_bit_cast(float, kIndexHeadScaleBits); }  // InHeadWeight
    __device__ static float scaled(float dot) { return dot; }
    __device__ static std::uint32_t key_of(float score) { return gi::score_key(score); }
};
using SelectView = strix::attn_core::group_select::PositionView<preset::indexer, kIndexListStride>;
