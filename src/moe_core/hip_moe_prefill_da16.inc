// qpf2k/moe-mi DA16 (STRIX_QPF2K_MOE_DA16=1; prefill only, tunes 80/82 with STRIX_QPF2K_MOE unset/0; default 0 = the base
// kernels). Included by hip_moe_q4k_a8_known_rows.hip inside its anonymous namespace after hip_moe_prefill_p1.inc.
//
// The down stages A = h (FP32, written by gate/up) scaled by 2^exponent(max |h| of the (row, slot)) and rounded to FP16
// (f16_from_f32) while staging, in every one of the D = hidden / Columns tiles of a batch: each h word is read from L2/DRAM
// D times as FP32 and converted D times (t4 attribution: the down without its A loads is 2.6 ms faster at T 8192).
// DA16: the LAST gate/up CTA of a batch to finish (per-batch arrival counter; release/acquire at agent scope) converts the
// batch's h once into an FP16 image in CSR order (image[(begin + a) * width + k] = the halves the down would stage, from
// the same f16_from_f32 on the same FP32 words with the same scale), and the down stages A as a copy of the image (half the
// bytes, no conversion). Every WMMA operand in LDS is the base's halves, so raw dots, h, max |h|, status and summary are the
// base's bytes. Failure paths: a guard-skipped batch (route/prologue failure, batch >= count) neither counts nor converts;
// the down keeps the base guard (summary[0] != 0 or batch >= count: return), so the image is read only when the base down
// would have run. The image and the counters are private scratch (not a contract view).
// MoE header reuse: STRIX_QPF2K_MOE_HDR=1 launches project_quantized_prefill_f16x_da16_mg (same bits; unset 0, decoder injects 1).
STRIX_MOE_PREFILL_SHARED_STATE(inline int& prefill_hdr_override(){static int v=-1;return v;})
inline bool prefill_hdr_reuse(bool gsq) {
    static const bool env=::strix::qpf2k::flag("STRIX_QPF2K_MOE_HDR", false, strix::EnvFlagMatch::exact);
    const int o=prefill_hdr_override();
    return !qpf2k::suppressed(qpf2k::Item::moe_hdr,gsq)&&(o<0?env:o!=0);
}
// MoE XOR rows (STRIX_QPF2K_MOE_XOR64): the 64-assignment DA16 tune (80) stages its LDS rows XOR-permuted (tune 88,
// F16Stage pitch 64 without padding: 40 KB, three 8-wave CTAs per WGP instead of two) from 3072 prompt rows; operands, WMMAs and
// the K order of every output are tune 80's, so the bytes are identical. Below 3072 rows the third CTA does not pay (measured).
// Same bits; unset 0, decoder injects 1.
STRIX_MOE_PREFILL_SHARED_STATE(inline int& prefill_xor64_override(){static int v=-1;return v;})
inline constexpr unsigned prefill_xor64_min_rows=3072U;
inline bool prefill_xor64(bool gsq) {
    static const bool env=::strix::qpf2k::flag("STRIX_QPF2K_MOE_XOR64", false, strix::EnvFlagMatch::exact);
    const int o=prefill_xor64_override();
    return !qpf2k::suppressed(qpf2k::Item::moe_xor64,gsq)&&(o<0?env:o!=0);
}
// Uniform DA16 activation issue (STRIX_QPF2K_MOE_DA16_ISSUE: unset = automatic, 1 = every tune, 0 = the masked issue):
// every lane issues both image loads of its part through the clamped pointer (moe_core/grouped_f16.hpp). Same operands
// and stores for every live row. Automatic: the XOR-row tune (88, 3072 to 4914 rows for 512 experts, top-10), where the
// down phase is 0.7 to 1.5 % shorter; tunes 80 and 82 measured no repeatable change and keep the masked issue.
STRIX_MOE_PREFILL_SHARED_STATE(inline int& prefill_da16_issue_override(){static int v=-1;return v;})
inline bool prefill_da16_uniform_issue(unsigned tune) {
    static const int env=strix::envcfg::integer("STRIX_QPF2K_MOE_DA16_ISSUE", -1);
    const int o=prefill_da16_issue_override();
    const int v=o<0?env:o;
    return v<0?tune==88U:v!=0;
}
// The kernel of a DA16 down entry for the selected issue policy (Tune is the caller's): K<Args..., true> or K<Args..., false>.
#define STRIX_DA16_ISSUE_KERNEL(K,...) (prefill_da16_uniform_issue(Tune)?K<__VA_ARGS__,true>:K<__VA_ARGS__,false>)
STRIX_MOE_PREFILL_SHARED_STATE(inline int& prefill_da16_override(){static int v=-1;return v;})
inline bool prefill_da16() {
    if(prefill_moe_gsq_off()&1U)return false;
    static const bool env=::strix::qpf2k::flag("STRIX_QPF2K_MOE_DA16", false, strix::EnvFlagMatch::exact);
    const int o=prefill_da16_override();
    return o<0?env:o==1;
}
// FP16 image of every (row, slot) h in CSR order: prefill_pool_rows x max_top_k assignments x width halves, width =
// max(max_rows, the widest expert of the reserving caller: reserve_prefill_pools(rows, image_width), e.g. the K-quant
// envelope's I 1536; a top-16 caller already reserves pool rows = rows x 16 / 10).
STRIX_MOE_PREFILL_SHARED_STATE(inline unsigned& da16_image_width(){static unsigned v=max_rows;return v;})
inline std::size_t da16_image_bytes(){return static_cast<std::size_t>(prefill_pool_rows())*max_top_k*da16_image_width()*2U;}
STRIX_MOE_PREFILL_SHARED_STATE(inline HipPrefillPool& da16_image_pool(){static HipPrefillPool pool;return pool;})
inline uint4* da16_image(bool setup = false) {
    auto& pool = da16_image_pool();
    return static_cast<uint4*>(pool.get(da16_image_bytes(),"DA16 image allocation",setup));
}
// K-quant envelope DA16 (enqueue_prefill_kquant): STRIX_QPF2K_MOE_DA16 = 0 or set_prefill_da16(0) keeps the plain f16x
// down (FP32 h staged and converted per column tile); unset / 1 converts each batch's h once (same halves, same bits).
inline bool prefill_da16_kquant() {
    static const int env=::strix::qpf2k::integer("STRIX_QPF2K_MOE_DA16", -1);
    const int o=prefill_da16_override();
    return (o<0?env:o)!=0;
}
// FAST lever STRIX_QPF2K_MOE_H_FP16 (default off; EXACT never sets it): the K-quant envelope's DA16 gate/up (tunes 80 / 82,
// 128 h columns per tile) stores FP16 h with a per-(row, slot, tile) power-of-two exponent instead of FP32 h, and the
// image writer rescales it (moe_core/swiglu_h_tiles.hpp): half the h bytes written and read. Image words can differ from
// the EXACT image only below the FP16 normal range (one subnormal step).
// The same switch drives the qpf2k/moe-mi DA16 gate/up (prefill_f16_launch, strix/moe_q51_prompt_plan.hpp h16_refusal),
// which the K-quant prompt envelope runs for its Q5_1 down triplet; that dispatch reads the request below.
inline bool prefill_h_fp16_requested() {
    static const bool env=strix::envcfg::flag("STRIX_QPF2K_MOE_H_FP16", false, strix::EnvFlagMatch::exact);
    return env;
}
inline bool prefill_h_fp16(unsigned outputs) {
    const bool on=prefill_h_fp16_requested()&&!::strix::qpf2k::baseline&&
        strix::moe_core::swiglu_h::h16_fits(outputs,F16Tile<80U>::Columns/2U);
    if(on) {
        static const bool witness=[]{std::fprintf(stderr,"qpf2k MoE K-quant envelope: FP16 h active (FAST)\n");return true;}();
        (void)witness;
    }
    return on;
}
// Test hook state: the last enqueue_prefill of this thread took the DA16 path.
STRIX_MOE_PREFILL_SHARED_STATE(inline bool& prefill_da16_flag(){static thread_local bool v=false;return v;})
// Per-batch arrival counters (cleared by one hipMemsetAsync per call); sized as the P1 pool for the largest batch bound.
inline unsigned da16_counter_words(){return static_cast<unsigned>(prefill_pool_rows()*10U/64U+1024U);}
STRIX_MOE_PREFILL_SHARED_STATE(inline unsigned* da16_counters(bool setup = false) {
    static HipPrefillPool pool;
    return static_cast<unsigned*>(pool.get(static_cast<std::size_t>(da16_counter_words())*sizeof(unsigned),
        "DA16 counters",setup,true));
})
// Gate/up: the base body (project_f16x_body, the same source the base kernel includes, Core 0) for (blockIdx.y, blockIdx.x),
// then the arrival count; the last arriving tile of the batch writes the batch's FP16 image (da16_write_batch_image,
// moe_core/hip_moe_da16_image_writer.inc, shared with the GSQ f16g gate/up).
// Reuse (MoE header reuse, STRIX_QPF2K_MOE_HDR): the body skips reloading the superblock header / Q5_K qh words that the
// register stage already holds (hip_moe_f16x_project_body.inc); the base kernel instantiates Reuse = false.
// Clamp (K-quant envelope, clamped routed experts): project_quantized_prefill_f16x_clamped's body (project_f16x_body_clamped, Q4_K).
// H16 (FAST, STRIX_QPF2K_MOE_H_FP16): the body stores FP16 h with a per-(row, slot, tile) exponent and the image writer
// rescales it (moe_core/swiglu_h_tiles.hpp); the FP32 h words are not written.
template<bool Q5K,unsigned Tune,bool Reuse,bool Listed=false,unsigned Tag=0U,bool Clamp=false,class Tile=F16TileX<Tune,0U>,bool H16=false>
__device__ __forceinline__ void project_quantized_prefill_f16x_da16_entry(const unsigned char* gate,const unsigned char* up,
    const PrefillRows& view,unsigned hidden,unsigned outputs,const uint4* a16,unsigned* arrive,uint4* image,const unsigned* list=nullptr,
    float swiglu_limit=0.0F) {
    using L=F16LdsOf<Tile>;
    __shared__ __align__(16) typename L::Stage sb[1];
    __shared__ typename L::Rows rows;
    __shared__ unsigned last;
    __shared__ float scale_of[Tile::Batch];
    if constexpr(Listed)if(blockIdx.y>=list[0])return;
    const unsigned batch=Listed?list[1U+blockIdx.y]:blockIdx.y;
    if constexpr(Clamp)project_f16x_body_clamped<Tune,Reuse,Tile>(gate,up,view,hidden,outputs,a16,batch,blockIdx.x,sb,rows,swiglu_limit);
    else{(void)swiglu_limit;project_f16x_body<Q5K,Tune,0U,Reuse,Tag,Tile,H16>(gate,up,view,hidden,outputs,a16,batch,blockIdx.x,sb,rows);}
    static_assert(!H16||!Clamp);
    // rows.row / rows.slot: the body's table of this batch (written before its K loop, never overwritten).
    da16_write_batch_image<Tile::Batch,H16?Tile::Columns/2U:0U>(view,batch,rows,outputs,arrive,image,last,scale_of);
}
template<bool Q5K,unsigned Tune>
__global__ __launch_bounds__((F16TileX<Tune,0U>::Threads)) void project_quantized_prefill_f16x_da16(const unsigned char* gate,const unsigned char* up,
    PrefillRows view,unsigned hidden,unsigned outputs,const uint4* a16,unsigned* arrive,uint4* image) {
    project_quantized_prefill_f16x_da16_entry<Q5K,Tune,false>(gate,up,view,hidden,outputs,a16,arrive,image);
}
template<bool Q5K,unsigned Tune,class Tile=F16TileX<Tune,0U>,bool H16=false>
__global__ __launch_bounds__((Tile::Threads)) void project_quantized_prefill_f16x_da16_mg(const unsigned char* gate,const unsigned char* up,
    PrefillRows view,unsigned hidden,unsigned outputs,const uint4* a16,unsigned* arrive,uint4* image) {
    project_quantized_prefill_f16x_da16_entry<Q5K,Tune,true,false,0U,false,Tile,H16>(gate,up,view,hidden,outputs,a16,arrive,image);
}

// The fixture and production dispatch share this specialization. K256
// scales stay in registers for four K64 steps. Neither the per-group factors
// nor the short-dequant exactness check and fallback move out of the body.
struct ReuseDecodedScalesTile : F16TileX<strix::moe_core::KQuantScaleReuse::tune,0U> {
    static constexpr bool ReuseDecodedScales=true;
};
STRIX_MOE_PREFILL_SHARED_STATE(
    struct PrefillScaleReuseState { bool suppressed=false; bool ran=false; };
    inline PrefillScaleReuseState& prefill_scale_reuse_state(){static thread_local PrefillScaleReuseState s;return s;}
)

inline bool prefill_scale_reuse_requested() {
    static const bool requested=::strix::qpf2k::flag("STRIX_QPF2K_MOE_REUSE_SCALES",false,strix::EnvFlagMatch::exact);
    return requested;
}
template<unsigned Tune>
void launch_da16_q4k_hdr(const detail::PrefillTail& pass,dim3 grid,const uint4* a16,unsigned* arrive,uint4* image,
                          bool other_schedule) {
    using Plan=strix::moe_core::KQuantScaleReuse;
    using Base=F16TileX<Tune,0U>;
    const auto launch=[&]<class Tile>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout,HIP_KERNEL_NAME(project_quantized_prefill_f16x_da16_mg<false,Tune,Tile>),
            grid,dim3(Tile::Threads),0,pass.stream,pass.gate,pass.up,pass.rows,pass.request.shape.hidden,
            pass.request.shape.rows,a16,arrive,image);
    };
    if constexpr(Tune==Plan::tune) {
        const bool requested=prefill_scale_reuse_requested();
        const bool q4k_pair=pass.request.gate_type==12U&&pass.request.up_type==12U;
        if(requested&&!prefill_scale_reuse_state().suppressed&&
           Plan::eligible(pass.tune,q4k_pair,pass.rows.route_bf16||pass.rows.route_i8,other_schedule)) {
            static const bool admitted=[] {
                const auto base=project_quantized_prefill_f16x_da16_mg<false,Tune,Base>;
                const auto cached=project_quantized_prefill_f16x_da16_mg<false,Tune,ReuseDecodedScalesTile>;
                hipFuncAttributes a{};
                int before=0,after=0;
                hip_check(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(cached)),"MoE scale reuse resources");
                hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&before,base,Base::Threads,0),"MoE header occupancy");
                hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&after,cached,Base::Threads,0),"MoE scale reuse occupancy");
                const bool ok=Plan::resources(a.localSizeBytes,before,after);
                std::fprintf(stderr,"moe-scale-reuse %s vgpr=%d lds=%zu local=%zu blocks=%d->%d\n",
                    ok?"ADMIT":"SKIP",a.numRegs,a.sharedSizeBytes,a.localSizeBytes,before,after);
                return ok;
            }();
            if(admitted) {
                launch.template operator()<ReuseDecodedScalesTile>();
                prefill_scale_reuse_state().ran=true;
                return;
            }
        }
    }
    launch.template operator()<Base>();
}
// K-quant envelope, clamped routed experts: project_quantized_prefill_f16x_clamped (header reuse on, same launch bounds) + the image.
template<unsigned Tune,class Tile=F16TileX<Tune,0U>>
__global__ __launch_bounds__((Tile::Threads),prefill_core2_min_waves(Tune,0U)) void project_quantized_prefill_f16x_clamped_da16(
    const unsigned char* gate,const unsigned char* up,PrefillRows view,unsigned hidden,unsigned outputs,const uint4* a16,unsigned* arrive,
    uint4* image,float swiglu_limit) {
    project_quantized_prefill_f16x_da16_entry<false,Tune,true,false,0U,true,Tile>(gate,up,view,hidden,outputs,a16,arrive,image,nullptr,swiglu_limit);
}
// Packed BF16 h (STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION=2, moe-kquant-bf16-activation-da16-v2; plan and byte / issue
// budget in strix/moe_kquant_activation_plan.hpp): the unclamped body with the header reuse, its compact epilogue (h
// rounded once to BF16, [slot][output] per prompt row, 2 B per value instead of 4) and the slot maximum of the stored
// values; the last tile of the batch converts the BF16 h into the same CSR-ordered FP16 image (da16_write_batch_image
// Bf16H). The down is the incumbent DA16 down, unchanged: same kernel, same WMMA and VALU issue, same image reads.
template<bool Q5K,unsigned Tune,class Tile>
__device__ __forceinline__ void project_f16x_body_bf16h(const unsigned char* gate,const unsigned char* up,const PrefillRows& view,
    unsigned hidden,unsigned outputs,const uint4* a16,const unsigned p1_batch,const unsigned p1_tile,
    typename F16LdsOf<Tile>::Stage* const p1_sb,typename F16LdsOf<Tile>::Rows& p1_rows) {
    constexpr unsigned Core=0U;
#define STRIX_F16X_BATCH_TILE const unsigned batch=p1_batch,tile=p1_tile;
#define STRIX_F16X_LDS(S,R) S* const sb=p1_sb; R& rows=p1_rows;
#define STRIX_F16X_HDR_REUSE true
#define STRIX_F16X_TILE Tile
#define STRIX_F16X_PROJECT_COMPACT_ACTIVATION true
#define STRIX_F16X_PROJECT_COMPACT_MAX true
#include "hip_moe_f16x_project_body.inc"
#undef STRIX_F16X_PROJECT_COMPACT_MAX
#undef STRIX_F16X_PROJECT_COMPACT_ACTIVATION
#undef STRIX_F16X_TILE
#undef STRIX_F16X_HDR_REUSE
#undef STRIX_F16X_BATCH_TILE
#undef STRIX_F16X_LDS
}
template<bool Q5K,unsigned Tune,class Tile=F16TileX<Tune,0U>>
__global__ __launch_bounds__((Tile::Threads)) void project_quantized_prefill_f16x_da16_bf16h(const unsigned char* gate,const unsigned char* up,
    PrefillRows view,unsigned hidden,unsigned outputs,const uint4* a16,unsigned* arrive,uint4* image) {
    static_assert(!f16_code_operand<Tile>);
    using L=F16LdsOf<Tile>;
    __shared__ __align__(16) typename L::Stage sb[1];
    __shared__ typename L::Rows rows;
    __shared__ unsigned last;
    __shared__ float scale_of[Tile::Batch];
    project_f16x_body_bf16h<Q5K,Tune,Tile>(gate,up,view,hidden,outputs,a16,blockIdx.y,blockIdx.x,sb,rows);
    da16_write_batch_image<Tile::Batch,0U,true>(view,blockIdx.y,rows,outputs,arrive,image,last,scale_of);
}
// Down: down_prefill_f16x (Core 0, no probe bits) with A staged from the image. B, the K chain and the epilogue are the base's.
template<bool Q51,unsigned Tune,bool UniformA>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void down_prefill_f16x_da16(const unsigned char* weights,PrefillRows view,
    unsigned hidden,unsigned width,const uint4* image) {
#define STRIX_DA16_BATCH_TILE const unsigned batch=blockIdx.y,tile=blockIdx.x;
#define STRIX_DA16_GUARD if(csr.summary[0]||batch>=csr.summary[2])return;
#define STRIX_DA16_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#include "strix/env_flags.hpp"
#define STRIX_DA16_UNIFORM_A UniformA
#include "hip_moe_da16_down_body.inc"
#undef STRIX_DA16_UNIFORM_A
#undef STRIX_DA16_BATCH_TILE
#undef STRIX_DA16_GUARD
#undef STRIX_DA16_LDS
}

// Certificate entry only; base entry and the K pipeline remain unchanged.
template<bool Q51,unsigned Tune,bool UniformA>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void down_prefill_f16x_da16_certificate(const unsigned char* weights,PrefillRows view,
    unsigned hidden,unsigned width,const uint4* image) {
    constexpr bool RouteBF16=false,RouteI8=false;
    [[maybe_unused]] constexpr unsigned route_top_k=0U;
#define STRIX_DA16_BATCH_TILE const unsigned batch=blockIdx.y,tile=blockIdx.x;
#define STRIX_DA16_GUARD if(csr.summary[0]||batch>=csr.summary[2])return;
#define STRIX_DA16_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#define STRIX_DA16_CERTIFICATE
#define STRIX_DA16_UNIFORM_A UniformA
#include "hip_moe_da16_down_body.inc"
#undef STRIX_DA16_UNIFORM_A
#undef STRIX_DA16_CERTIFICATE
#undef STRIX_DA16_BATCH_TILE
#undef STRIX_DA16_GUARD
#undef STRIX_DA16_LDS
}

// Candidate-only entry; the incumbent certificate kernel retains its name and specialization.
template<bool Q51,unsigned Tune,bool UniformA>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void down_prefill_f16x_da16_certificate_bf16(const unsigned char* weights,PrefillRows view,
    unsigned hidden,unsigned width,const uint4* image) {
    constexpr bool RouteBF16=true,RouteI8=false;
    [[maybe_unused]] constexpr unsigned route_top_k=0U;
#define STRIX_DA16_BATCH_TILE const unsigned batch=blockIdx.y,tile=blockIdx.x;
#define STRIX_DA16_GUARD if(csr.summary[0]||batch>=csr.summary[2])return;
#define STRIX_DA16_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#define STRIX_DA16_CERTIFICATE
#define STRIX_DA16_UNIFORM_A UniformA
#include "hip_moe_da16_down_body.inc"
#undef STRIX_DA16_UNIFORM_A
#undef STRIX_DA16_CERTIFICATE
#undef STRIX_DA16_BATCH_TILE
#undef STRIX_DA16_GUARD
#undef STRIX_DA16_LDS
}

// Plain BF16 slot image (STRIX_PREFILL_MOE_KQUANT_BF16 on the K-quant prompt envelope's Q5_1 down triplet,
// strix/moe_q51_prompt_plan.hpp): down_prefill_f16x_da16 with the packed BF16 store of the K-quant / GSQ downs
// (moe_route_bf16_store_pair) and no certificate sidecar; the envelope's ordered merge reads the image (zeroing form).
// Same K chain, staging and WMMA issue as the FP32 entry; only the epilogue store differs.
template<bool Q51,unsigned Tune,bool UniformA>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void down_prefill_f16x_da16_bf16(const unsigned char* weights,PrefillRows view,
    unsigned hidden,unsigned width,const uint4* image) {
#define STRIX_DA16_BATCH_TILE const unsigned batch=blockIdx.y,tile=blockIdx.x;
#define STRIX_DA16_GUARD if(csr.summary[0]||batch>=csr.summary[2])return;
#define STRIX_DA16_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#define STRIX_DA16_ROUTE_BF16_PAIR
#define STRIX_DA16_UNIFORM_A UniformA
#include "hip_moe_da16_down_body.inc"
#undef STRIX_DA16_UNIFORM_A
#undef STRIX_DA16_ROUTE_BF16_PAIR
#undef STRIX_DA16_BATCH_TILE
#undef STRIX_DA16_GUARD
#undef STRIX_DA16_LDS
}

template<bool Q51,unsigned Tune,bool UniformA>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void down_prefill_f16x_da16_certificate_i8(const unsigned char* weights,PrefillRows view,
    unsigned hidden,unsigned width,const uint4* image,unsigned route_top_k) {
    constexpr bool RouteBF16=true,RouteI8=true;
#define STRIX_DA16_BATCH_TILE const unsigned batch=blockIdx.y,tile=blockIdx.x;
#define STRIX_DA16_GUARD if(csr.summary[0]||batch>=csr.summary[2])return;
#define STRIX_DA16_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#define STRIX_DA16_CERTIFICATE
#define STRIX_DA16_UNIFORM_A UniformA
#include "hip_moe_da16_down_body.inc"
#undef STRIX_DA16_UNIFORM_A
#undef STRIX_DA16_CERTIFICATE
#undef STRIX_DA16_BATCH_TILE
#undef STRIX_DA16_GUARD
#undef STRIX_DA16_LDS
}
