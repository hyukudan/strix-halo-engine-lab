#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/hip_arch_caps.hpp"
#include "strix/hip_moe_q4k_a8_probe.hpp"
#include "strix/hip_moe_a8_down.hpp"
#include "strix/hip_moe_int4_g128_ref.hpp"
#include "strix/hip_moe_q4k_a8_known_rows.hpp"
#include "strix/moe/declared_exp.hpp"
#include "strix/moe/routed_window_batch.hpp"
#include "strix/hip_launch_context.hpp"
#include "strix/deferred_moe_status.hpp"
#include "strix/moe_slot_merge.hpp"
#include "core/weight_decode.hpp"
#include "moe_core/expert_batch_decode_plan.hpp"
#include "moe_core/int4_g128_a8_trait.hpp"
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "Q4K A8G32 requires nonfinite checks and strict floating-point semantics"
#endif
#include <hip/hip_fp16.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#pragma clang fp contract(off)
#include "strix/hip_gsq_a8_groups.hpp"
namespace strix::moe_q4k_a8 {
namespace {
// Explicit target option -fhip-fp32-correctly-rounded-divide-sqrt is mandatory.
// The available compiler lowers /; the declared OCML rte entry point did not link.
// Actual IR/ISA, denormal modes and independent device RN oracles remain required.
__device__ float divide_rne(float a, float b) { return a/b; }
__device__ int dot(int a, unsigned b, int acc) {
    return STRIX_HIP_SUDOT4(true,a,false,static_cast<int>(b),acc,false);
}
__device__ unsigned factor(uint4 header, unsigned group, bool minimum) {
    const unsigned shift = 8U*(group&3U);
    const unsigned a=(header.y>>shift)&255U,b=(header.z>>shift)&255U,c=(header.w>>shift)&255U;
    return group<4U ? (minimum?b:a)&63U : minimum ? (c>>4U)|((b>>6U)<<4U) : (c&15U)|((a>>6U)<<4U);
}
__device__ float half_float(unsigned bits) { return __half2float(__ushort_as_half(static_cast<unsigned short>(bits))); }
__global__ void validate_routes(const unsigned* routes, unsigned top_k, unsigned experts, unsigned* status) {
    if (threadIdx.x<top_k && routes[threadIdx.x]>=experts) atomicOr(status,invalid_route);
}
// One CTA quantizes one row; returns the CTA-uniform failure bits (0 when skipped).
template<bool Bf16>
__device__ unsigned quantize_row(const void* input, unsigned hidden, signed char* codes, float* deltas,
    int* sums, unsigned initial_status) {
    __shared__ __align__(16) signed char local_codes[max_hidden];
    __shared__ __align__(16) float local_deltas[max_hidden/32U];
    __shared__ __align__(16) int local_sums[max_hidden/32U];
    __shared__ unsigned bad;
    if(threadIdx.x==0) bad=0;
    __syncthreads();
    if(initial_status!=0) return 0;
    const unsigned lane=threadIdx.x&31U,wave=threadIdx.x/32U;
    for(unsigned group=wave;group<hidden/32U;group+=blockDim.x/32U) {
        const unsigned i=group*32U+lane;
        float x;
        if constexpr(Bf16) x=__uint_as_float(static_cast<unsigned>(static_cast<const unsigned short*>(input)[i])<<16U);
        else x=static_cast<const float*>(input)[i];
        if(!isfinite(x)) {atomicOr(&bad,nonfinite_activation);x=0.0F;}
        float a=fabsf(x);
        for(int stride=16;stride!=0;stride/=2) a=fmaxf(a,strix::hip_wave32_dpp::xor32(a, stride));
        float delta=a==0.0F?1.0F:divide_rne(a,127.0F);
        if(!(delta>0.0F) || !isfinite(delta)) {atomicOr(&bad,invalid_delta);delta=1.0F;}
        const float rounded=rintf(divide_rne(x,delta));
        const int code=static_cast<int>(fminf(127.0F,fmaxf(-127.0F,rounded)));
        local_codes[i]=static_cast<signed char>(code);
        int sum=code;
        for(int stride=16;stride!=0;stride/=2) sum+=strix::hip_wave32_dpp::xor32(sum, stride);
        if(lane==0) {local_deltas[group]=delta;local_sums[group]=sum;}
    }
    __syncthreads();
    if(bad!=0) return bad;
    for(unsigned i=threadIdx.x;i<hidden;i+=blockDim.x) codes[i]=local_codes[i];
    for(unsigned i=threadIdx.x;i<hidden/32U;i+=blockDim.x) {deltas[i]=local_deltas[i];sums[i]=local_sums[i];}
    return 0;
}
template<bool Bf16>
__global__ void quantize(const void* input, unsigned hidden, signed char* codes, float* deltas,
    int* sums, unsigned* status) {
    __shared__ unsigned initial_status;
    if(threadIdx.x==0) initial_status=*status;
    __syncthreads();
    const unsigned bad=quantize_row<Bf16>(input,hidden,codes,deltas,sums,initial_status);
    if(bad!=0 && threadIdx.x==0) atomicOr(status,bad);
}
// Parallel transcription of the stable CSR: assignment a=r*top_k+s is placed at
// offsets[e]+#{a'<a with expert e}, i.e. rows then slots ascending per expert.
// Only defined entries are written. Experts <= 512 <= blockDim. The union holds
// the first `active` rows; batches keep the physical `rows` cap of the kernels (at most 8:
// opt-in 16-row cohorts use 16-assignment batches). Histogram
// buckets saturate at 8. Rows: the by-value PrologueRows or a wide cohort union's PrologueRowsTable, whose
// assignments (up to max_cohort_assignments) exceed the CTA and are strided over it.
template<unsigned Assignments,class Body> __device__ __forceinline__ void each_assignment(unsigned count,Body&& body) {
    if constexpr(Assignments<=1024U){if(threadIdx.x<count)body(static_cast<unsigned>(threadIdx.x));}
    else for(unsigned a=threadIdx.x;a<count;a+=blockDim.x)body(a);
}
template<class Rows,unsigned Assignments,bool PackedBatches>
__device__ void build_csr(const Rows& v, unsigned rows, unsigned active, unsigned experts, unsigned top_k, unsigned batch_cap) {
    const auto& csr=v.csr;
    const unsigned t=threadIdx.x,count=active*top_k;
    __shared__ unsigned expert_of[Assignments],first[Assignments],start[512],scan[3][512],hist[16],failure,duplicates,maximum;
    const unsigned cap=min(rows,batch_cap);
    if(t==0){failure=0U;duplicates=0U;maximum=0U;}
    if(t<16U)hist[t]=0U;
    __syncthreads();
    each_assignment<Assignments>(count,[&](unsigned a) {
        const unsigned e=v.routes[a/top_k][a%top_k];expert_of[a]=e;
        if(e>=experts||!isfinite(v.route_weights[a/top_k][a%top_k]))atomicOr(&failure,invalid_route);
    });
    __syncthreads();
    if(failure){if(t<32U)csr.summary[t]=t==0U?failure:t==3U?count:t==6U?active:t==7U?1U:0U;return;}
    each_assignment<Assignments>(count,[&](unsigned x){unsigned f=1U;for(unsigned a=x-x%top_k;a<x;++a)f&=expert_of[a]!=expert_of[x];first[x]=f;});
    __syncthreads();
    unsigned n=0U,unique=0U;
    if(t<experts)for(unsigned a=0;a<count;++a)if(expert_of[a]==t){++n;unique+=first[a];}
    const unsigned nb=(n+cap-1U)/cap;
    if(t<512U){scan[0][t]=n;scan[1][t]=n!=0U;scan[2][t]=nb;}
    __syncthreads();
    for(unsigned d=1U;d<512U;d<<=1U) {
        unsigned x[3]={};
        if(t>=d&&t<512U)for(unsigned k=0;k<3U;++k)x[k]=scan[k][t-d];
        __syncthreads();
        if(t>=d&&t<512U)for(unsigned k=0;k<3U;++k)scan[k][t]+=x[k];
        __syncthreads();
    }
    if(t<experts) {
        const unsigned off=scan[0][t]-n,touched=scan[1][t]-(n!=0U),batch=scan[2][t]-nb;
        start[t]=off;csr.offsets[t]=off;
        if(t==experts-1U)csr.offsets[experts]=off+n;
        if(n) {
            csr.touched[touched]=t;atomicAdd(&hist[min(unique,8U)-1U],1U);atomicAdd(&duplicates,n-unique);atomicMax(&maximum,n);
            for(unsigned b=0;b<nb;++b) {
                const unsigned begin=off+b*cap,count_in_batch=min(cap,n-b*cap);
                if constexpr(PackedBatches)csr.experts[batch+b]=moe::pack_routed_window_batch({t,begin,count_in_batch});
                else csr.experts[batch+b]=t;
                csr.begins[batch+b]=begin;
                atomicAdd(&hist[8U+min(8U,count_in_batch)-1U],1U);
            }
        }
    }
    __syncthreads();
    each_assignment<Assignments>(count,[&](unsigned x) {
        const unsigned e=expert_of[x];unsigned rank=0U;
        for(unsigned a=0;a<x;++a)rank+=expert_of[a]==e;
        csr.rows[start[e]+rank]=x/top_k;csr.slots[start[e]+rank]=x%top_k;
    });
    if(t==0U)csr.begins[scan[2][511]]=count;
    if(t<32U)csr.summary[t]=t==1U?scan[1][511]:t==2U?scan[2][511]:t==3U?count:t==4U?duplicates:t==5U?maximum:
        t==6U?active:t==7U?1U:t>=8U&&t<24U?hist[t-8U]:0U;
}
// Window prologue, 1024-thread CTA per row: the incumbent clear, both route
// validators and the quantizer in their original order; status is written
// once by thread 0. CTA `rows` builds the CSR of the first `active` rows concurrently.
template<bool Bf16,class Rows=known_rows::PrologueRows,unsigned Assignments=known_rows::max_assignments,bool PackedBatches=false>
__global__ void window_prologue(Rows v, unsigned rows, unsigned hidden, unsigned top_k, unsigned experts,
    unsigned clear_words, unsigned active, unsigned batch_cap) {
    const unsigned row=blockIdx.x;
    if(row==rows){build_csr<Rows,Assignments,PackedBatches>(v,rows,active,experts,top_k,batch_cap);return;}
    __shared__ unsigned route_bits;
    if(threadIdx.x==0) route_bits=0;
    for(unsigned i=threadIdx.x;i<clear_words;i+=blockDim.x) v.clear[row][i]=0.0F;
    __syncthreads();
    if(threadIdx.x<top_k && (v.routes[row][threadIdx.x]>=experts || !isfinite(v.route_weights[row][threadIdx.x])))
        atomicOr(&route_bits,invalid_route);
    __syncthreads();
    const unsigned bad=quantize_row<Bf16>(v.input[row],hidden,v.codes[row],v.deltas[row],v.sums[row],route_bits);
    if(threadIdx.x==0) *v.status[row]=route_bits|bad;
}
template<class T> __device__ __forceinline__ T* stride_row(known_rows::StridedRows<T> v,unsigned r) {
    return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(v.base)+static_cast<std::uint64_t>(r)*v.stride);
}
// Prefill rows: the window prologue's row CTA on strided views (CSR built separately).
template<bool Bf16>
__global__ void prefill_prologue(known_rows::PrefillRows v, unsigned hidden, unsigned top_k, unsigned experts,
    unsigned clear_words) {
    const unsigned row=blockIdx.x;
    __shared__ unsigned route_bits;
    if(threadIdx.x==0) route_bits=0;
    float* clear=stride_row(v.clear,row);
    for(unsigned i=threadIdx.x;i<clear_words;i+=blockDim.x) clear[i]=0.0F;
    __syncthreads();
    if(threadIdx.x<top_k && (stride_row(v.routes,row)[threadIdx.x]>=experts || !isfinite(stride_row(v.route_weights,row)[threadIdx.x])))
        atomicOr(&route_bits,invalid_route);
    __syncthreads();
    const unsigned bad=quantize_row<Bf16>(stride_row(v.input,row),hidden,stride_row(v.codes,row),stride_row(v.deltas,row),
        stride_row(v.sums,row),route_bits);
    if(threadIdx.x==0) *stride_row(v.status,row)=route_bits|bad;
}
// One serial row (STRIX_MOE_R1_GLUE_FUSE): the window prologue's row CTA on the serial bindings. It replaces the clear of
// the accumulation and status words, validate_routes_kernel (route index or nonfinite weight -> invalid_route),
// validate_routes (route index -> invalid_route) and quantize: the same status word (route bits, else the quantizer's
// bits), the same codes/deltas/sums and the same zeroed accumulation.
template<bool Bf16>
__global__ void serial_prologue(const void* input, const unsigned* routes, const float* route_weights, float* clear,
    unsigned clear_words, unsigned hidden, unsigned top_k, unsigned experts, signed char* codes, float* deltas, int* sums,
    unsigned* status) {
    __shared__ unsigned route_bits;
    if(threadIdx.x==0) route_bits=0;
    for(unsigned i=threadIdx.x;i<clear_words;i+=blockDim.x) clear[i]=0.0F;
    __syncthreads();
    if(threadIdx.x<top_k && (routes[threadIdx.x]>=experts || !isfinite(route_weights[threadIdx.x])))
        atomicOr(&route_bits,invalid_route);
    __syncthreads();
    const unsigned bad=quantize_row<Bf16>(input,hidden,codes,deltas,sums,route_bits);
    if(threadIdx.x==0) *status=route_bits|bad;
}
// Q4_K term of one 256-block for lane pair p (g32 groups 2p, 2p+1), half h = lane&1: a0/a1 are the lane's 16 codes of each
// group, deltas/sums the row's g32 headers. Shared by `project` (gate/up) and the Q4_K down trait (down_rawdots_kq<12>).
__device__ __forceinline__ float q4k_pair_term(uint4 hd,uint4 q,int4 a0,int4 a1,unsigned p,unsigned block,
    const float* local_deltas,const int* local_sums) {
    constexpr unsigned mask=0x0f0f0f0fU;
    int r0=dot(a0.x,q.x&mask,0);r0=dot(a0.y,q.y&mask,r0);r0=dot(a0.z,q.z&mask,r0);r0=dot(a0.w,q.w&mask,r0);
    int r1=dot(a1.x,(q.x>>4U)&mask,0);r1=dot(a1.y,(q.y>>4U)&mask,r1);r1=dot(a1.z,(q.z>>4U)&mask,r1);r1=dot(a1.w,(q.w>>4U)&mask,r1);
    r0+=strix::hip_wave32_dpp::xor32(r0, 1);r1+=strix::hip_wave32_dpp::xor32(r1, 1);
    const unsigned g0=2U*p,g1=g0+1U;
    const int i0=static_cast<int>(factor(hd,g0,false))*r0,i1=static_cast<int>(factor(hd,g1,false))*r1;
    const int j0=static_cast<int>(factor(hd,g0,true))*local_sums[block*8U+g0];
    const int j1=static_cast<int>(factor(hd,g1,true))*local_sums[block*8U+g1];
    const float d=half_float(hd.x&65535U),dm=half_float(hd.x>>16U);
    const float u0=d*static_cast<float>(i0),v0=dm*static_cast<float>(j0),t0=u0-v0;
    const float u1=d*static_cast<float>(i1),v1=dm*static_cast<float>(j1),t1=u1-v1;
    const float c0=local_deltas[block*8U+g0]*t0,c1=local_deltas[block*8U+g1]*t1;
    return c0+c1;
}
__global__ void project(const unsigned char* gate,const unsigned char* up,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,const unsigned* status,
    float* output,unsigned hidden,unsigned rows) {
    __shared__ __align__(16) signed char local_codes[max_hidden];
    __shared__ __align__(16) float local_deltas[max_hidden/32U];
    __shared__ __align__(16) int local_sums[max_hidden/32U];
    // Prior kernels are on the same stream; this kernel never changes status.
    if(*status!=0) return;
    for(unsigned i=threadIdx.x;i<hidden;i+=256U) local_codes[i]=codes[i];
    for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U) {local_deltas[i]=deltas[i];local_sums[i]=sums[i];}
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned which=blockIdx.y,slot=blockIdx.z,expert=routes[slot];
    const unsigned blocks=hidden/256U;
    const auto* weights=(which==0?gate:up)+(static_cast<unsigned long long>(expert)*rows+row)*blocks*144U;
    float acc=0.0F;
    #pragma unroll 1
    for(unsigned block=0;block<blocks;++block) {
        const auto* packed=weights+block*144U;
        const uint4 hd=*reinterpret_cast<const uint4*>(packed);
        const uint4 q=*reinterpret_cast<const uint4*>(packed+16U+c*16U);
        const int4 a0=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+h*16U);
        const int4 a1=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+32U+h*16U);
        const float paired=q4k_pair_term(hd,q,a0,a1,p,block,local_deltas,local_sums);
        acc=acc+paired;
    }
    // Only c0 is observable. c0 receives exactly ((p0+p1)+(p2+p3)).
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
    if(c==0) output[(slot*2U+which)*rows+row]=acc;
}
// Distinct unsigned-five-bit format; incumbent Q4K symbol/body above stays literal.
__global__ void project_q5k(const unsigned char* gate,const unsigned char* up,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,const unsigned* status,
    float* output,unsigned hidden,unsigned rows) {
    __shared__ __align__(16) signed char local_codes[max_hidden];
    __shared__ __align__(16) float local_deltas[max_hidden/32U];
    __shared__ __align__(16) int local_sums[max_hidden/32U];
    // Prior kernels are on the same stream; this kernel never changes status.
    if(*status!=0) return;
    for(unsigned i=threadIdx.x;i<hidden;i+=256U) local_codes[i]=codes[i];
    for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U) {local_deltas[i]=deltas[i];local_sums[i]=sums[i];}
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned which=blockIdx.y,slot=blockIdx.z,expert=routes[slot];
    const unsigned blocks=hidden/256U;
    const auto* weights=(which==0?gate:up)+(static_cast<unsigned long long>(expert)*rows+row)*blocks*176U;
    float acc=0.0F;
    #pragma unroll 1
    for(unsigned block=0;block<blocks;++block) {
        const auto* packed=weights+block*176U;
        const uint4 hd=*reinterpret_cast<const uint4*>(packed);
        const uint4 q=*reinterpret_cast<const uint4*>(packed+48U+c*16U);
        const int4 a0=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+h*16U);
        const int4 a1=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+32U+h*16U);
        const uint4 qh=*reinterpret_cast<const uint4*>(packed+16U+h*16U);
        constexpr unsigned mask=0x0f0f0f0fU;
        const auto g0=2U*p,g1=g0+1U;
        const uint4 q0{(q.x&mask)|(((qh.x>>g0)&0x01010101U)<<4U),
            (q.y&mask)|(((qh.y>>g0)&0x01010101U)<<4U),
            (q.z&mask)|(((qh.z>>g0)&0x01010101U)<<4U),
            (q.w&mask)|(((qh.w>>g0)&0x01010101U)<<4U)};
        const uint4 q1{((q.x>>4U)&mask)|(((qh.x>>g1)&0x01010101U)<<4U),
            ((q.y>>4U)&mask)|(((qh.y>>g1)&0x01010101U)<<4U),
            ((q.z>>4U)&mask)|(((qh.z>>g1)&0x01010101U)<<4U),
            ((q.w>>4U)&mask)|(((qh.w>>g1)&0x01010101U)<<4U)};
        int r0=dot(a0.x,q0.x,0);r0=dot(a0.y,q0.y,r0);r0=dot(a0.z,q0.z,r0);r0=dot(a0.w,q0.w,r0);
        int r1=dot(a1.x,q1.x,0);r1=dot(a1.y,q1.y,r1);r1=dot(a1.z,q1.z,r1);r1=dot(a1.w,q1.w,r1);
        r0+=strix::hip_wave32_dpp::xor32(r0, 1);r1+=strix::hip_wave32_dpp::xor32(r1, 1);
        const int i0=static_cast<int>(factor(hd,g0,false))*r0,i1=static_cast<int>(factor(hd,g1,false))*r1;
        const int j0=static_cast<int>(factor(hd,g0,true))*local_sums[block*8U+g0];
        const int j1=static_cast<int>(factor(hd,g1,true))*local_sums[block*8U+g1];
        const float d=half_float(hd.x&65535U),dm=half_float(hd.x>>16U);
        const float u0=d*static_cast<float>(i0),v0=dm*static_cast<float>(j0),t0=u0-v0;
        const float u1=d*static_cast<float>(i1),v1=dm*static_cast<float>(j1),t1=u1-v1;
        const float c0=local_deltas[block*8U+g0]*t0,c1=local_deltas[block*8U+g1]*t1;
        const float paired=c0+c1;
        acc=acc+paired;
    }
    // Only c0 is observable. c0 receives exactly ((p0+p1)+(p2+p3)).
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
    if(c==0) output[(slot*2U+which)*rows+row]=acc;
}
// GSQ-RCO Q2_0 gate/up (q20_numerical_identity): 8 lanes per output row, lane c owns the A8 groups
// g = c (mod 8). Group g = half g%2 of the 18-byte block g/2 (fp16 d, then 64 2-bit codes, element j
// at bits 2(j%4) of byte j/4): each code byte expands to one u8x4 word in element order.
__device__ __forceinline__ unsigned q20_word(unsigned byte) {
    return (byte|(byte<<6U)|(byte<<12U)|(byte<<18U))&0x03030303U;
}
__device__ __forceinline__ unsigned q20_u16(const unsigned char* p) {
    return static_cast<unsigned>(p[0])|(static_cast<unsigned>(p[1])<<8U);
}
// delta_g * (d * float(I - S)) of one 32-code group: half of `block`, activation image `a` (8 words).
__device__ __forceinline__ float q20_group(const unsigned char* block,unsigned half,const int* a,int sum,float delta) {
    const auto* codes=block+2U+half*8U;
    const unsigned w01=q20_u16(codes),w23=q20_u16(codes+2U),w45=q20_u16(codes+4U),w67=q20_u16(codes+6U);
    int integer=dot(a[0],q20_word(w01&255U),0);integer=dot(a[1],q20_word(w01>>8U),integer);
    integer=dot(a[2],q20_word(w23&255U),integer);integer=dot(a[3],q20_word(w23>>8U),integer);
    integer=dot(a[4],q20_word(w45&255U),integer);integer=dot(a[5],q20_word(w45>>8U),integer);
    integer=dot(a[6],q20_word(w67&255U),integer);integer=dot(a[7],q20_word(w67>>8U),integer);
    const float d=half_float(q20_u16(block));
    const float scaled=d*static_cast<float>(integer-sum);
    return delta*scaled;
}
__global__ void project_q20(const unsigned char* gate,const unsigned char* up,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,const unsigned* status,
    float* output,unsigned hidden,unsigned rows) {
    __shared__ __align__(16) signed char local_codes[max_hidden];
    __shared__ __align__(16) float local_deltas[max_hidden/32U];
    __shared__ __align__(16) int local_sums[max_hidden/32U];
    if(*status!=0) return;
    for(unsigned i=threadIdx.x;i<hidden;i+=256U) local_codes[i]=codes[i];
    for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U) {local_deltas[i]=deltas[i];local_sums[i]=sums[i];}
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,c=lane&7U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned which=blockIdx.y,slot=blockIdx.z,expert=routes[slot];
    const unsigned groups=hidden/32U;
    const auto* weights=(which==0?gate:up)+(static_cast<unsigned long long>(expert)*rows+row)*(hidden/64U)*18U;
    float acc=0.0F;
    #pragma unroll 1
    for(unsigned g=c;g<groups;g+=8U) {
        const float value=q20_group(weights+(g/2U)*18U,g&1U,reinterpret_cast<const int*>(local_codes+g*32U),
            local_sums[g],local_deltas[g]);
        acc=acc+value;
    }
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 1);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
    if(c==0) output[(slot*2U+which)*rows+row]=acc;
}
// GSQ IQ gate/up (gsq_a8_groups.hpp): project_q20 lanes/tree with signed int8 group weights.
template<std::uint32_t T>
__global__ void project_iq(const unsigned char* gate,const unsigned char* up,const unsigned* routes,
    const signed char* codes,const float* deltas,const unsigned* status,
    float* output,unsigned hidden,unsigned rows) {
    __shared__ __align__(16) signed char local_codes[max_hidden];
    __shared__ __align__(16) float local_deltas[max_hidden/32U];
    if(*status!=0) return;
    for(unsigned i=threadIdx.x;i<hidden;i+=256U) local_codes[i]=codes[i];
    for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U) local_deltas[i]=deltas[i];
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,c=lane&7U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned which=blockIdx.y,slot=blockIdx.z,expert=routes[slot];
    const unsigned groups=hidden/32U;
    const auto* weights=(which==0?gate:up)+(static_cast<unsigned long long>(expert)*rows+row)*gsq_a8::row_bytes(T,hidden);
    float acc=0.0F;
    #pragma unroll 1
    for(unsigned g=c;g<groups;g+=8U) {
        const auto x=gsq_a8::iq_group<T>(weights,g);
        const float value=gsq_a8::iq_apply<T>(x,reinterpret_cast<const int*>(local_codes+g*32U),local_deltas[g]);
        acc=acc+value;
    }
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 1);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
    if(c==0) output[(slot*2U+which)*rows+row]=acc;
}
// Native 68B/group symmetric INT4 g128 gate/up (int4_g128_numerical_identity): 8 lanes per output row,
// half = c >> 2 owns 128-groups G = 2k + half, sub = c & 3 owns g32 sub-group 4G + sub.
// Per 128-group: scale * ((t0 + t1) + (t2 + t3)) where t_s = delta * float(dot(nibble, a) - 8 * sum_a).
__global__ void project_int4_g128(const unsigned char* gate,const unsigned char* up,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,const unsigned* status,
    float* output,unsigned hidden,unsigned rows) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    __shared__ __align__(16) signed char local_codes[max_hidden];
    __shared__ __align__(16) float local_deltas[max_hidden/32U];
    __shared__ __align__(16) int local_sums[max_hidden/32U];
    if(*status!=0) return;
    for(unsigned i=threadIdx.x;i<hidden;i+=256U) local_codes[i]=codes[i];
    for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U) {local_deltas[i]=deltas[i];local_sums[i]=sums[i];}
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,c=lane&7U,half=c>>2U,sub=c&3U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned which=blockIdx.y,slot=blockIdx.z,expert=routes[slot];
    const unsigned groups128=hidden/g128::kGroupSize;
    const auto* weights=(which==0?gate:up)+(static_cast<unsigned long long>(expert)*rows+row)*groups128*g128::kBlockBytes;
    float acc=0.0F;
    #pragma unroll 1
    for(unsigned g128_idx=half;g128_idx<groups128;g128_idx+=2U) {
        const auto sg=g128::load_subgroup(weights+g128_idx*g128::kBlockBytes,sub);
        const unsigned g32=g128_idx*4U+sub;
        const float term=g128::group_term_quad(sg,reinterpret_cast<const int*>(local_codes+g32*32U),
            local_sums[g32],local_deltas[g32]);
        acc=acc+term;
    }
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
    if(c==0) output[(slot*2U+which)*rows+row]=acc;
}
// Two independent projection DAGs consume the same staged activation values.
// Keep all affine corrections, operand order and rounding boundaries literal.
__device__ __forceinline__ float paired_shared(const unsigned char* packed,int4 a0,int4 a1,
    int s0,int s1,float e0,float e1,unsigned c,unsigned p) {
    const uint4 hd=*reinterpret_cast<const uint4*>(packed);
    const uint4 q=*reinterpret_cast<const uint4*>(packed+16U+c*16U);
    constexpr unsigned mask=0x0f0f0f0fU;
    int r0=dot(a0.x,q.x&mask,0);r0=dot(a0.y,q.y&mask,r0);r0=dot(a0.z,q.z&mask,r0);r0=dot(a0.w,q.w&mask,r0);
    int r1=dot(a1.x,(q.x>>4U)&mask,0);r1=dot(a1.y,(q.y>>4U)&mask,r1);r1=dot(a1.z,(q.z>>4U)&mask,r1);r1=dot(a1.w,(q.w>>4U)&mask,r1);
    r0+=strix::hip_wave32_dpp::xor32(r0, 1);r1+=strix::hip_wave32_dpp::xor32(r1, 1);
    const unsigned g0=2U*p,g1=g0+1U;
    const int i0=static_cast<int>(factor(hd,g0,false))*r0,i1=static_cast<int>(factor(hd,g1,false))*r1;
    const int j0=static_cast<int>(factor(hd,g0,true))*s0;
    const int j1=static_cast<int>(factor(hd,g1,true))*s1;
    const float d=half_float(hd.x&65535U),dm=half_float(hd.x>>16U);
    const float u0=d*static_cast<float>(i0),v0=dm*static_cast<float>(j0),t0=u0-v0;
    const float u1=d*static_cast<float>(i1),v1=dm*static_cast<float>(j1),t1=u1-v1;
    const float c0=e0*t0,c1=e1*t1;
    return c0+c1;
}
__global__ void project_shared_expert_gate_and_up(const unsigned char* gate,const unsigned char* up,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,const unsigned* status,
    float* output,unsigned hidden,unsigned rows) {
    __shared__ __align__(16) signed char local_codes[max_hidden];
    __shared__ __align__(16) float local_deltas[max_hidden/32U];
    __shared__ __align__(16) int local_sums[max_hidden/32U];
    if(*status!=0) return;
    for(unsigned i=threadIdx.x;i<hidden;i+=256U) local_codes[i]=codes[i];
    for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U) {local_deltas[i]=deltas[i];local_sums[i]=sums[i];}
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned slot=blockIdx.z,expert=routes[slot],blocks=hidden/256U;
    const auto offset=(static_cast<unsigned long long>(expert)*rows+row)*blocks*144U;
    const auto* gate_weights=gate+offset;const auto* up_weights=up+offset;
    const unsigned g0=2U*p,g1=g0+1U;
    float acc_gate=0.0F,acc_up=0.0F;
    #pragma unroll 1
    for(unsigned block=0;block<blocks;++block) {
        const int4 a0=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+h*16U);
        const int4 a1=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+32U+h*16U);
        const int s0=local_sums[block*8U+g0],s1=local_sums[block*8U+g1];
        const float e0=local_deltas[block*8U+g0],e1=local_deltas[block*8U+g1];
        const float paired_gate=paired_shared(gate_weights+block*144U,a0,a1,s0,s1,e0,e1,c,p);
        acc_gate=acc_gate+paired_gate;
        const float paired_up=paired_shared(up_weights+block*144U,a0,a1,s0,s1,e0,e1,c,p);
        acc_up=acc_up+paired_up;
    }
    acc_gate=acc_gate+strix::hip_wave32_dpp::xor32(acc_gate, 2);acc_gate=acc_gate+strix::hip_wave32_dpp::xor32(acc_gate, 4);
    acc_up=acc_up+strix::hip_wave32_dpp::xor32(acc_up, 2);acc_up=acc_up+strix::hip_wave32_dpp::xor32(acc_up, 4);
    if(c==0) {output[(slot*2U+0U)*rows+row]=acc_gate;output[(slot*2U+1U)*rows+row]=acc_up;}
}
__global__ void division_receipt(const unsigned* a,const unsigned* b,unsigned* output,unsigned count) {
    const unsigned i=blockIdx.x*256U+threadIdx.x;
    if(i<count) output[i]=__float_as_uint(divide_rne(__uint_as_float(a[i]),__uint_as_float(b[i])));
}
__global__ void half_conversion(unsigned* output) {
    const unsigned i=blockIdx.x*256U+threadIdx.x;
    output[i]=__float_as_uint(half_float(i));
}
using strix::hip_check;
}
namespace {
void admit_q5k_stream(hipStream_t stream) {
    if (!stream || stream == hipStreamLegacy || stream == hipStreamPerThread)
        throw std::invalid_argument("Q5K A8 requires explicitly owned eager stream");
    const auto* context = current_hip_launch_context();
    if (context && (context->stream != stream || context->graph_capture || context->status.arena_base ||
        context->arguments.memory.arena_base))
        throw std::invalid_argument("Q5K A8 rejects graph or foreign launch context");
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    hip_check(hipStreamIsCapturing(stream,&capture),"Q5K A8 capture query");
    if (capture != hipStreamCaptureStatusNone)
        throw std::invalid_argument("Q5K A8 rejects capture before enqueue");
}
}
namespace {
bool requires_eager_q5k_stream(WeightOperand op) {
    return op == WeightOperand::q5_k || op == WeightOperand::q2_0 || op == WeightOperand::iq2_s ||
           op == WeightOperand::iq3_xxs || op == WeightOperand::iq3_s || op == WeightOperand::iq4_xs;
}
void enqueue_projection(const Request& request,const Bindings& b,hipStream_t stream) {
    auto* status=reinterpret_cast<unsigned*>(b.status.address);
    const auto* routes=reinterpret_cast<const unsigned*>(b.routes.address);
    auto* codes=reinterpret_cast<signed char*>(b.codes.address);auto* deltas=reinterpret_cast<float*>(b.deltas.address);
    auto* sums=reinterpret_cast<int*>(b.sums.address);
    const WeightOperand gate_op = resolved_gate_operand(request);
    const auto iq=[&]<std::uint32_t T>(){
        STRIX_HIP_LAUNCH(Wave32, project_iq<T><<<dim3(request.shape.rows/32U,2,request.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.gate.address),reinterpret_cast<const unsigned char*>(b.up.address),
            routes,codes,deltas,status,reinterpret_cast<float*>(b.output.address),request.shape.hidden,request.shape.rows));
    };
    if (gate_op == WeightOperand::int4_g128) {
        STRIX_HIP_LAUNCH(Wave32, project_int4_g128<<<dim3(request.shape.rows/32U,2,request.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.gate.address),reinterpret_cast<const unsigned char*>(b.up.address),
            routes,codes,deltas,sums,status,reinterpret_cast<float*>(b.output.address),request.shape.hidden,request.shape.rows));
    } else if (gate_op == WeightOperand::iq2_s) iq.template operator()<gsq_a8::type_iq2_s>();
    else if (gate_op == WeightOperand::iq3_xxs) iq.template operator()<gsq_a8::type_iq3_xxs>();
    else if (gate_op == WeightOperand::iq3_s) iq.template operator()<gsq_a8::type_iq3_s>();
    else if (gate_op == WeightOperand::iq4_xs) iq.template operator()<gsq_a8::type_iq4_xs>();
    else if (gate_op == WeightOperand::q2_0) {
        STRIX_HIP_LAUNCH(Wave32, project_q20<<<dim3(request.shape.rows/32U,2,request.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.gate.address),reinterpret_cast<const unsigned char*>(b.up.address),
            routes,codes,deltas,sums,status,reinterpret_cast<float*>(b.output.address),request.shape.hidden,request.shape.rows));
    } else if (gate_op == WeightOperand::q5_k) {
        STRIX_HIP_LAUNCH(Wave32, project_q5k<<<dim3(request.shape.rows/32U,2,request.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.gate.address),reinterpret_cast<const unsigned char*>(b.up.address),
            routes,codes,deltas,sums,status,reinterpret_cast<float*>(b.output.address),request.shape.hidden,request.shape.rows));
    } else {
        STRIX_HIP_LAUNCH(Wave32, project<<<dim3(request.shape.rows/32U,2,request.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.gate.address),reinterpret_cast<const unsigned char*>(b.up.address),
            routes,codes,deltas,sums,status,reinterpret_cast<float*>(b.output.address),request.shape.hidden,request.shape.rows));
    }
    hip_check(hipGetLastError(),"Q4K A8 projection enqueue");
}
} // namespace
void enqueue_probe(const Request& request,const Bindings& b,hipStream_t stream) {
    validate(request,b);
    if (requires_eager_q5k_stream(resolved_gate_operand(request))) admit_q5k_stream(stream);
    hip_check(hipPeekAtLastError(),"Q4K A8 pre-enqueue stale error");
    auto* status=reinterpret_cast<unsigned*>(b.status.address);
    const auto* routes=reinterpret_cast<const unsigned*>(b.routes.address);
    STRIX_HIP_LAUNCH(Wave32, validate_routes<<<1,32,0,stream>>>(routes,request.shape.top_k,request.shape.experts,status));
    hip_check(hipGetLastError(),"Q4K A8 route enqueue");
    const void* input=reinterpret_cast<const void*>(b.input.address);
    auto* codes=reinterpret_cast<signed char*>(b.codes.address);auto* deltas=reinterpret_cast<float*>(b.deltas.address);
    auto* sums=reinterpret_cast<int*>(b.sums.address);
    if(request.input==InputKind::bf16) STRIX_HIP_LAUNCH(Wave32, quantize<true><<<1,256,0,stream>>>(input,request.shape.hidden,codes,deltas,sums,status));
    else STRIX_HIP_LAUNCH(Wave32, quantize<false><<<1,256,0,stream>>>(input,request.shape.hidden,codes,deltas,sums,status));
    hip_check(hipGetLastError(),"Q4K A8 quantizer enqueue");
    enqueue_projection(request,b,stream);
}
void enqueue_serial_prologue_probe(const Request& request,const Bindings& b,float* clear,unsigned clear_words,
    const float* route_weights,hipStream_t stream) {
    validate(request,b);
    if (requires_eager_q5k_stream(resolved_gate_operand(request))) admit_q5k_stream(stream);
    if(!clear || !route_weights || request.shape.top_k>1024U) throw std::invalid_argument("Q4K A8 serial prologue bindings are invalid");
    hip_check(hipPeekAtLastError(),"Q4K A8 pre-enqueue stale error");
    auto* status=reinterpret_cast<unsigned*>(b.status.address);
    const auto* routes=reinterpret_cast<const unsigned*>(b.routes.address);
    const void* input=reinterpret_cast<const void*>(b.input.address);
    auto* codes=reinterpret_cast<signed char*>(b.codes.address);auto* deltas=reinterpret_cast<float*>(b.deltas.address);
    auto* sums=reinterpret_cast<int*>(b.sums.address);
    if(request.input==InputKind::bf16) STRIX_HIP_LAUNCH(Wave32, serial_prologue<true><<<1,1024,0,stream>>>(input,routes,route_weights,clear,clear_words,
        request.shape.hidden,request.shape.top_k,request.shape.experts,codes,deltas,sums,status));
    else STRIX_HIP_LAUNCH(Wave32, serial_prologue<false><<<1,1024,0,stream>>>(input,routes,route_weights,clear,clear_words,
        request.shape.hidden,request.shape.top_k,request.shape.experts,codes,deltas,sums,status));
    hip_check(hipGetLastError(),"Q4K A8 serial prologue enqueue");
    enqueue_projection(request,b,stream);
}
void enqueue_probe_shared_expert_gate_and_up(const Request& request,const Bindings& b,hipStream_t stream) {
    validate(request,b);
    if (resolved_gate_operand(request) != WeightOperand::q4_k) throw std::invalid_argument("shared gate/up staging supports Q4K only");
    hip_check(hipPeekAtLastError(),"Q4K A8 pre-enqueue stale error");
    auto* status=reinterpret_cast<unsigned*>(b.status.address);
    const auto* routes=reinterpret_cast<const unsigned*>(b.routes.address);
    STRIX_HIP_LAUNCH(Wave32, validate_routes<<<1,32,0,stream>>>(routes,request.shape.top_k,request.shape.experts,status));
    hip_check(hipGetLastError(),"Q4K A8 route enqueue");
    const void* input=reinterpret_cast<const void*>(b.input.address);
    auto* codes=reinterpret_cast<signed char*>(b.codes.address);auto* deltas=reinterpret_cast<float*>(b.deltas.address);
    auto* sums=reinterpret_cast<int*>(b.sums.address);
    if(request.input==InputKind::bf16) STRIX_HIP_LAUNCH(Wave32, quantize<true><<<1,256,0,stream>>>(input,request.shape.hidden,codes,deltas,sums,status));
    else STRIX_HIP_LAUNCH(Wave32, quantize<false><<<1,256,0,stream>>>(input,request.shape.hidden,codes,deltas,sums,status));
    hip_check(hipGetLastError(),"Q4K A8 quantizer enqueue");
    STRIX_HIP_LAUNCH(Wave32, project_shared_expert_gate_and_up<<<dim3(request.shape.rows/32U,1,request.shape.top_k),256,0,stream>>>(
        reinterpret_cast<const unsigned char*>(b.gate.address),reinterpret_cast<const unsigned char*>(b.up.address),
        routes,codes,deltas,sums,status,reinterpret_cast<float*>(b.output.address),request.shape.hidden,request.shape.rows));
    hip_check(hipGetLastError(),"Q4K A8 shared gate/up projection enqueue");
}
void enqueue_quantize_only(const Request& request,const Bindings& b,hipStream_t stream) {
    validate(request,b);
    if (requires_eager_q5k_stream(resolved_gate_operand(request))) admit_q5k_stream(stream);
    hip_check(hipPeekAtLastError(),"Q4K A8 pre-enqueue stale error");
    auto* status=reinterpret_cast<unsigned*>(b.status.address);
    const auto* routes=reinterpret_cast<const unsigned*>(b.routes.address);
    STRIX_HIP_LAUNCH(Wave32, validate_routes<<<1,32,0,stream>>>(routes,request.shape.top_k,request.shape.experts,status));
    hip_check(hipGetLastError(),"Q4K A8 route enqueue");
    const void* input=reinterpret_cast<const void*>(b.input.address);
    auto* codes=reinterpret_cast<signed char*>(b.codes.address);auto* deltas=reinterpret_cast<float*>(b.deltas.address);
    auto* sums=reinterpret_cast<int*>(b.sums.address);
    if(request.input==InputKind::bf16)STRIX_HIP_LAUNCH(Wave32, quantize<true><<<1,256,0,stream>>>(input,request.shape.hidden,codes,deltas,sums,status));
    else STRIX_HIP_LAUNCH(Wave32, quantize<false><<<1,256,0,stream>>>(input,request.shape.hidden,codes,deltas,sums,status));
    hip_check(hipGetLastError(),"Q4K A8 quantizer enqueue");
}
namespace known_rows {
void enqueue_prologue(const Request& request,const PrologueRows& rows,unsigned count,unsigned clear_words,hipStream_t stream,
    unsigned active, unsigned batch_cap, bool packed_batches) {
    if(!active) active=count;
    if(count==0U||count>known_rows::max_union_rows||count*request.shape.top_k>known_rows::max_assignments||request.shape.experts>512U||active>count)
        throw std::invalid_argument("A8 window prologue geometry is invalid");
    hip_check(hipPeekAtLastError(),"A8 window prologue stale error");
    if(packed_batches) {
        if(!moe::routed_window_single_read_supported(count,true,false) || batch_cap==0U || batch_cap>16U)
            throw std::invalid_argument("single-read window prologue geometry is invalid");
        if(request.input==InputKind::bf16) STRIX_HIP_LAUNCH(Wave32,
            (window_prologue<true,PrologueRows,max_assignments,true><<<count+1U,1024,0,stream>>>(
                rows,count,request.shape.hidden,request.shape.top_k,request.shape.experts,clear_words,active,batch_cap)));
        else STRIX_HIP_LAUNCH(Wave32,
            (window_prologue<false,PrologueRows,max_assignments,true><<<count+1U,1024,0,stream>>>(
                rows,count,request.shape.hidden,request.shape.top_k,request.shape.experts,clear_words,active,batch_cap)));
    } else if(request.input==InputKind::bf16)STRIX_HIP_LAUNCH(Wave32, window_prologue<true><<<count+1U,1024,0,stream>>>(rows,count,request.shape.hidden,request.shape.top_k,request.shape.experts,clear_words,active,batch_cap));
    else STRIX_HIP_LAUNCH(Wave32, window_prologue<false><<<count+1U,1024,0,stream>>>(rows,count,request.shape.hidden,request.shape.top_k,request.shape.experts,clear_words,active,batch_cap));
    hip_check(hipGetLastError(),"A8 window prologue enqueue");
}
void enqueue_prologue(const Request& request,const PrologueRowsTable& rows,unsigned count,unsigned clear_words,hipStream_t stream,
    unsigned active, unsigned batch_cap) {
    if(!active) active=count;
    if(count==0U||count>known_rows::max_cohort_union_rows||count*request.shape.top_k>known_rows::max_cohort_assignments||
       request.shape.experts>512U||active>count)
        throw std::invalid_argument("A8 wide window prologue geometry is invalid");
    hip_check(hipPeekAtLastError(),"A8 wide window prologue stale error");
    constexpr unsigned wide=known_rows::max_cohort_assignments;
    if(request.input==InputKind::bf16)STRIX_HIP_LAUNCH(Wave32, (window_prologue<true,PrologueRowsTable,wide><<<count+1U,1024,0,stream>>>(rows,count,request.shape.hidden,request.shape.top_k,request.shape.experts,clear_words,active,batch_cap)));
    else STRIX_HIP_LAUNCH(Wave32, (window_prologue<false,PrologueRowsTable,wide><<<count+1U,1024,0,stream>>>(rows,count,request.shape.hidden,request.shape.top_k,request.shape.experts,clear_words,active,batch_cap)));
    hip_check(hipGetLastError(),"A8 wide window prologue enqueue");
}
void enqueue_prefill_prologue(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,hipStream_t stream,
    bool kquant_gate_a8) {
    const unsigned top_k_max=kquant_gate_a8?c1_max_top_k:max_top_k;
    if(count<16U||count%8U||count>q51_known_rows::prefill_max_rows||request.shape.top_k>top_k_max||request.shape.experts>max_experts)
        throw std::invalid_argument("A8 prefill prologue geometry is invalid");
    hip_check(hipPeekAtLastError(),"A8 prefill prologue stale error");
    if(request.input==InputKind::bf16)STRIX_HIP_LAUNCH(Wave32, prefill_prologue<true><<<count,1024,0,stream>>>(rows,request.shape.hidden,request.shape.top_k,request.shape.experts,clear_words));
    else STRIX_HIP_LAUNCH(Wave32, prefill_prologue<false><<<count,1024,0,stream>>>(rows,request.shape.hidden,request.shape.top_k,request.shape.experts,clear_words));
    hip_check(hipGetLastError(),"A8 prefill prologue enqueue");
}
} // namespace known_rows
void enqueue_division_probe(const std::uint32_t* a,const std::uint32_t* b,std::uint32_t* output,unsigned count,hipStream_t stream) {
    if(!a || !b || !output || count==0) throw std::invalid_argument("invalid division receipt bindings");
    STRIX_HIP_LAUNCH(Wave32, division_receipt<<<(count+255U)/256U,256,0,stream>>>(a,b,output,count));hip_check(hipGetLastError(),"Q4K A8 division receipt enqueue");
}
void enqueue_half_conversion_probe(std::uint32_t* output,hipStream_t stream) {
    if(output==nullptr) throw std::invalid_argument("null half conversion destination");
    STRIX_HIP_LAUNCH(Wave32, half_conversion<<<256,256,0,stream>>>(output));hip_check(hipGetLastError(),"Q4K A8 half conversion enqueue");
}

// A8 down is a separate, explicitly selected numerical contract.
// The incumbent Q4K quantize/project arithmetic bodies above remain unchanged.
namespace {
__device__ void down_error(unsigned* status,unsigned* aggregate,unsigned bits) {
    atomicOr(status,bits);
    if(aggregate) atomicOr(aggregate,down_aggregate_error);
}
// Producer body. Clamp = the shared activation trait (strix::moe::swiglu_clamp) on the projections before silu(g) * u; the
// fail-closed check stays on the raw projections, so a nonfinite projection is never hidden by the clamp.
template<bool Clamp>
__device__ __forceinline__ void down_activation_body(float* intermediates,const unsigned* routes,
    signed char* codes,float* deltas,int* sums,unsigned* status,unsigned* aggregate,
    unsigned width,unsigned experts,float limit) {
    if(*status!=0) return;
    const unsigned lane=threadIdx.x&31U,wave=threadIdx.x/32U;
    const unsigned group=blockIdx.x*8U+wave,slot=blockIdx.y;
    if(group>=width/32U) return; // whole wave inactive, no cross-wave collectives
    if(routes[slot]>=experts) {if(lane==0) down_error(status,aggregate,down_invalid_route);return;}
    const unsigned at=slot*2U*width+group*32U+lane;
    const float g=intermediates[at],u=intermediates[at+width];
    float gc=g,uc=u;
    if constexpr(Clamp) {const auto clamped=strix::moe::swiglu_clamp(g,u,limit);gc=clamped.gate;uc=clamped.up;}
    else static_cast<void>(limit);
    const float h=(gc/(1.0F+expf(-gc)))*uc;
    const unsigned bad=static_cast<unsigned>(__ballot(!isfinite(g)||!isfinite(u)||!isfinite(h)));
    if(bad!=0) {if(lane==0) down_error(status,aggregate,down_nonfinite_activation);return;}
    float a=fabsf(h);
    for(int stride=16;stride!=0;stride/=2) a=fmaxf(a,strix::hip_wave32_dpp::xor32(a, stride));
    const bool tiny=a>0.0F && a<0x1p-119F;
    const float delta=a==0.0F || tiny?1.0F:divide_rne(a,127.0F);
    const float rounded=tiny?0.0F:rintf(divide_rne(h,delta));
    const int code=static_cast<int>(fminf(127.0F,fmaxf(-127.0F,rounded)));
    int sum=code;
    for(int stride=16;stride!=0;stride/=2) sum+=strix::hip_wave32_dpp::xor32(sum, stride);
    intermediates[at]=h;
    codes[slot*width+group*32U+lane]=static_cast<signed char>(code);
    if(lane==0) {deltas[slot*(width/32U)+group]=delta;sums[slot*(width/32U)+group]=sum;}
}
__global__ void down_activation_quantize(float* intermediates,const unsigned* routes,
    signed char* codes,float* deltas,int* sums,unsigned* status,unsigned* aggregate,
    unsigned width,unsigned experts) {
    down_activation_body<false>(intermediates,routes,codes,deltas,sums,status,aggregate,width,experts,0.0F);
}
__global__ void down_activation_quantize_clamped(float* intermediates,const unsigned* routes,
    signed char* codes,float* deltas,int* sums,unsigned* status,unsigned* aggregate,
    unsigned width,unsigned experts,float limit) {
    down_activation_body<true>(intermediates,routes,codes,deltas,sums,status,aggregate,width,experts,limit);
}
// Q6_K term of one 256-block for lane pair p, half h (`project`'s lane layout): groups g0 = 2p, g1 = 2p+1 of half n = p/2
// are quarters 2(p&1) and 2(p&1)+1; the lane holds elements 16h..16h+15 of each, i.e. exactly the 16-element sub-block of
// scale 2g+h. part = s * sum (q-32)*a per lane, J = part + xor1(part) = s0*I0 + s1*I1 (exact int32), c_g = delta*(d*J).
struct Q4kLane { uint4 hd,q; };
struct Q6kLane { uint4 low0,low1,high; int s0,s1; unsigned d; };
__device__ __forceinline__ Q6kLane q6k_lane_load(const unsigned char* block,unsigned p,unsigned h) {
    const unsigned n=p/2U;
    Q6kLane x;  // 210-byte blocks: byte-aligned vectors (2-byte row alignment only)
    __builtin_memcpy(&x.low0,block+n*64U+h*16U,16U);
    __builtin_memcpy(&x.low1,block+n*64U+32U+h*16U,16U);
    __builtin_memcpy(&x.high,block+128U+n*32U+h*16U,16U);
    x.s0=static_cast<int>(static_cast<signed char>(block[192U+4U*p+h]));       // scale 2*g0+h, g0 = 2p
    x.s1=static_cast<int>(static_cast<signed char>(block[192U+4U*p+2U+h]));    // scale 2*g1+h, g1 = 2p+1
    x.d=static_cast<unsigned>(block[208])|(static_cast<unsigned>(block[209])<<8U);
    return x;
}
__device__ __forceinline__ int q6k_words_dot(uint4 low,uint4 high,unsigned ls,unsigned hs,int4 a) {
    const unsigned lw[4]={low.x,low.y,low.z,low.w},hw[4]={high.x,high.y,high.z,high.w};
    const int aw[4]={a.x,a.y,a.z,a.w};
    int integer=0;
#pragma unroll
    for(unsigned k=0;k<4U;++k) {
        const unsigned q=((lw[k]>>ls)&0x0f0f0f0fU)|(((hw[k]>>hs)&0x03030303U)<<4U);
        const int w=static_cast<int>(((q|0x80808080U)-0x20202020U)^0x80808080U);  // bytewise q - 32, no borrow
        integer=STRIX_HIP_SUDOT4(true,aw[k],true,w,integer,false);
    }
    return integer;
}
__device__ __forceinline__ float q6k_pair_term(const Q6kLane& x,int4 a0,int4 a1,unsigned p,unsigned block,
    const float* local_deltas) {
    const unsigned ls=4U*(p&1U),g0=2U*p,g1=g0+1U;
    int j0=x.s0*q6k_words_dot(x.low0,x.high,ls,ls,a0),j1=x.s1*q6k_words_dot(x.low1,x.high,ls,ls+2U,a1);
    j0+=strix::hip_wave32_dpp::xor32(j0, 1);j1+=strix::hip_wave32_dpp::xor32(j1, 1);
    const float d=half_float(x.d);
    const float c0=local_deltas[block*8U+g0]*(d*static_cast<float>(j0));
    const float c1=local_deltas[block*8U+g1]*(d*static_cast<float>(j1));
    return c0+c1;
}
// K-quant down trait (Q4_K 12, Q6_K 14) of the C1 core: `project`'s grid and lanes over one slot's A8 activation, staged
// once per CTA in LDS (hip_moe_rca: an LDS-routed operand is free; a global A stream is the bound), every weight byte read
// by one lane, and all of a lane's blocks requested before the first product (one block in flight per wave otherwise).
template<std::uint32_t T>
__global__ __launch_bounds__(256) void down_rawdots_kq(const unsigned char* weights,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts) {
    static_assert(T==12U || T==14U);
    __shared__ __align__(16) signed char local_codes[c1_max_rows];
    __shared__ __align__(16) float local_deltas[c1_max_rows/32U];
    __shared__ __align__(16) int local_sums[c1_max_rows/32U];
    if(*status!=0) return;
    const unsigned slot=blockIdx.y,expert=routes[slot];
    if(expert>=experts) {if(threadIdx.x==0) down_error(status,aggregate,down_invalid_route);return;}
    for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
        *reinterpret_cast<int4*>(local_codes+i)=*reinterpret_cast<const int4*>(codes+slot*width+i);
    for(unsigned i=threadIdx.x;i<width/32U;i+=256U) {local_deltas[i]=deltas[slot*(width/32U)+i];local_sums[i]=sums[slot*(width/32U)+i];}
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U,blocks=width/256U;
    constexpr unsigned block_bytes=T==12U?144U:210U,max_blocks=c1_max_rows/256U;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*blocks*block_bytes;
    // Unconditional loads (a block past the row re-reads the last one and is never used), as project_window.
    using Lane=std::conditional_t<T==12U,Q4kLane,Q6kLane>;
    Lane staged[max_blocks];
#pragma unroll
    for(unsigned i=0;i<max_blocks;++i) {
        const auto* packed=row_weights+min(i,blocks-1U)*block_bytes;
        if constexpr(T==12U) {staged[i].hd=*reinterpret_cast<const uint4*>(packed);staged[i].q=*reinterpret_cast<const uint4*>(packed+16U+c*16U);}
        else staged[i]=q6k_lane_load(packed,p,h);
    }
    float acc=0.0F;
#pragma unroll
    for(unsigned block=0;block<max_blocks;++block) if(block<blocks) {
        const int4 a0=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+h*16U);
        const int4 a1=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+32U+h*16U);
        float paired;
        if constexpr(T==12U) paired=q4k_pair_term(staged[block].hd,staged[block].q,a0,a1,p,block,local_deltas,local_sums);
        else paired=q6k_pair_term(staged[block],a0,a1,p,block,local_deltas);
        acc=acc+paired;
    }
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
    if(c==0) rawdots[slot*hidden+row]=acc;
}
// Native 68B/group symmetric INT4 g128 down trait (int4_g128_a8_down_numerical_identity):
// 8 lanes per output row, LDS-staged activation, all 128-group slices staged in registers before compute.
__global__ __launch_bounds__(256) void down_rawdots_int4_g128(const unsigned char* weights,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    __shared__ __align__(16) signed char local_codes[c1_max_rows];
    __shared__ __align__(16) float local_deltas[c1_max_rows/32U];
    __shared__ __align__(16) int local_sums[c1_max_rows/32U];
    if(*status!=0) return;
    const unsigned slot=blockIdx.y,expert=routes[slot];
    if(expert>=experts) {if(threadIdx.x==0) down_error(status,aggregate,down_invalid_route);return;}
    for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
        *reinterpret_cast<int4*>(local_codes+i)=*reinterpret_cast<const int4*>(codes+slot*width+i);
    for(unsigned i=threadIdx.x;i<width/32U;i+=256U) {local_deltas[i]=deltas[slot*(width/32U)+i];local_sums[i]=sums[slot*(width/32U)+i];}
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,c=lane&7U,half=c>>2U,sub=c&3U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned groups128=width/g128::kGroupSize;
    constexpr unsigned max_pairs=c1_max_rows/(2U*g128::kGroupSize);  // 6 pairs = 30 VGPRs
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*groups128*g128::kBlockBytes;
    g128::SubGroup staged[max_pairs];
#pragma unroll
    for(unsigned i=0;i<max_pairs;++i) {
        const unsigned g128_idx=min(2U*i+half,groups128-1U);
        staged[i]=g128::load_subgroup(row_weights+g128_idx*g128::kBlockBytes,sub);
    }
    float acc=0.0F;
#pragma unroll
    for(unsigned i=0;i<max_pairs;++i) {
        const unsigned g128_idx=2U*i+half;
        if(g128_idx<groups128) {
            const unsigned g32=g128_idx*4U+sub;
            const float term=g128::group_term_quad(staged[i],reinterpret_cast<const int*>(local_codes+g32*32U),
                local_sums[g32],local_deltas[g32]);
            acc=acc+term;
        }
    }
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
    if(c==0) rawdots[slot*hidden+row]=acc;
}
__device__ unsigned down_u16(const unsigned char* p) {
    return static_cast<unsigned>(p[0])|(static_cast<unsigned>(p[1])<<8U);
}
__device__ unsigned down_u32(const unsigned char* p) {
    // Q8_0 rows have34-byte blocks: never require a misaligned dword load.
    return down_u16(p)|(down_u16(p+2U)<<16U);
}
__device__ unsigned down_q51_word(const unsigned char* block,unsigned first) {
    const unsigned high=down_u32(block+4U);
    unsigned result=0;
    #pragma unroll
    for(unsigned j=0;j<4U;++j) {
        const unsigned i=first+j;
        const unsigned packed=block[8U+i%16U];
        const unsigned low=(i<16U?packed:packed>>4U)&15U;
        const unsigned q=low|(((high>>i)&1U)<<4U);
        result|=q<<(8U*j);
    }
    return result;
}
template<bool Q51>
__device__ __forceinline__ void down_rawdots_rows(const unsigned char* weights,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts) {
    if(*status!=0) return;
    const unsigned lane=threadIdx.x&31U,owner=lane&3U;
    const unsigned row=blockIdx.x*64U+(threadIdx.x/32U)*8U+lane/4U;
    const unsigned slot=blockIdx.y,expert=routes[slot],groups=width/32U;
    if(expert>=experts) {if(threadIdx.x==0) down_error(status,aggregate,down_invalid_route);return;}
    constexpr unsigned block_bytes=Q51?24U:34U;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*groups*block_bytes;
    float acc=0.0F;
    #pragma unroll 1
    for(unsigned group=owner;group<groups;group+=4U) {
        const auto* packed=row_weights+group*block_bytes;
        const auto* image=reinterpret_cast<const int*>(codes+slot*width+group*32U);
        int integer=0;
        #pragma unroll
        for(unsigned word=0;word<8U;++word) {
            if constexpr(Q51) integer=dot(image[word],down_q51_word(packed,word*4U),integer);
            else integer=STRIX_HIP_SUDOT4(true,image[word],true,
                static_cast<int>(down_u32(packed+2U+word*4U)),integer,false);
        }
        const float d=half_float(down_u16(packed));
        const float first=d*static_cast<float>(integer);
        float combined=first;
        if constexpr(Q51) {
            const float m=half_float(down_u16(packed+2U));
            const float correction=m*static_cast<float>(sums[slot*groups+group]);
            combined=first+correction;
        }
        const float contribution=deltas[slot*groups+group]*combined;
        acc=acc+contribution;
    }
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 1);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
    if(owner==0) rawdots[slot*hidden+row]=acc;
}
// Q2_0 down (q20_a8_down_numerical_identity): down_rawdots lanes and tree, group g = half g%2 of block
// g/2; contribution delta * (d * float(I - S)).
__device__ __forceinline__ void down_rawdots_q20_rows(const unsigned char* weights,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts) {
    if(*status!=0) return;
    const unsigned lane=threadIdx.x&31U,owner=lane&3U;
    const unsigned row=blockIdx.x*64U+(threadIdx.x/32U)*8U+lane/4U;
    const unsigned slot=blockIdx.y,expert=routes[slot],groups=width/32U;
    if(expert>=experts) {if(threadIdx.x==0) down_error(status,aggregate,down_invalid_route);return;}
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*(width/64U)*18U;
    float acc=0.0F;
    #pragma unroll 1
    for(unsigned group=owner;group<groups;group+=4U) {
        const float contribution=q20_group(row_weights+(group/2U)*18U,group&1U,
            reinterpret_cast<const int*>(codes+slot*width+group*32U),sums[slot*groups+group],deltas[slot*groups+group]);
        acc=acc+contribution;
    }
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 1);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
    if(owner==0) rawdots[slot*hidden+row]=acc;
}
// GSQ IQ4_NL down: down_rawdots lanes and tree, contribution delta * (d * float(I)).
template<std::uint32_t T>
__device__ __forceinline__ void down_rawdots_iq_rows(const unsigned char* weights,const unsigned* routes,
    const signed char* codes,const float* deltas,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts) {
    if(*status!=0) return;
    const unsigned lane=threadIdx.x&31U,owner=lane&3U;
    const unsigned row=blockIdx.x*64U+(threadIdx.x/32U)*8U+lane/4U;
    const unsigned slot=blockIdx.y,expert=routes[slot],groups=width/32U;
    if(expert>=experts) {if(threadIdx.x==0) down_error(status,aggregate,down_invalid_route);return;}
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*gsq_a8::row_bytes(T,width);
    float acc=0.0F;
    #pragma unroll 1
    for(unsigned group=owner;group<groups;group+=4U) {
        const auto x=gsq_a8::iq_group<T>(row_weights,group);
        const float contribution=gsq_a8::iq_apply<T>(x,reinterpret_cast<const int*>(codes+slot*width+group*32U),
            deltas[slot*groups+group]);
        acc=acc+contribution;
    }
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 1);
    acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
    if(owner==0) rawdots[slot*hidden+row]=acc;
}
// Slot-merge epilogue trait of the down launches (strix/moe_slot_merge.hpp): off when tail.tickets is null.
// Every thread of every block reaches it (the row bodies above have no barrier). Per output the merge is the
// incumbent q4k_a8_serial_tail_kernel's: +0 seed, slots 0..top_k-1 in index order, v_fmac with the route weight
// as src0, the same finite threshold, accumulation written only where the incumbent writes it, the commit only
// from a clean final status, status |= 8 and the first-error record from the final status. The status the tile
// sees equals the status the incumbent tail read: bits set inside this launch come from invalid routes, which
// every tile's own block of that slot sets before its ticket.
__device__ void slot_merge_epilogue(const SlotMergeTail& t,const float* rawdots,const unsigned* routes,
    unsigned* status,unsigned hidden,unsigned experts) {
    namespace sm=strix::moe_slot_merge;
    if(t.tickets==nullptr) return;
    __shared__ unsigned last,initial,flagged,first_invalid;
    __shared__ float slot_weight[sm::max_slots];
    __threadfence(); // every writing lane releases its partials device-wide
    __syncthreads();
    if(threadIdx.x==0) {
        __threadfence(); // and orders them before this block's ticket
        last=sm::last_arrival(atomicAdd(&t.tickets[blockIdx.x],1U),gridDim.y)?1U:0U;
        first_invalid=gridDim.y;
    }
    __syncthreads();
    if(last==0U) return;
    __threadfence(); // acquire: every slot partial of this row tile is visible
    if(threadIdx.x==0) initial=*static_cast<volatile unsigned*>(status);
    // One parallel load of the route weights and the first invalid route (the kernel wrote global memory, so these
    // are vector loads: staged once instead of one dependent round trip per slot).
    if(threadIdx.x<gridDim.y) {
        slot_weight[threadIdx.x]=t.route_weights[threadIdx.x];
        if(routes[threadIdx.x]>=experts) atomicMin(&first_invalid,threadIdx.x);
    }
    __syncthreads();
    if(initial==0U && threadIdx.x<sm::tile_rows) {
        const unsigned out=blockIdx.x*sm::tile_rows+threadIdx.x;
        // The incumbent loop stops at the first invalid route and then writes nothing: the same outcome.
        const bool written=first_invalid==gridDim.y;
        float current=0.0F;
        if(written) {
            float dots[sm::max_slots];
#pragma unroll
            for(unsigned slot=0;slot<sm::max_slots;++slot)
                if(slot<gridDim.y) dots[slot]=rawdots[static_cast<std::uint64_t>(slot)*hidden+out];
#pragma unroll
            for(unsigned slot=0;slot<sm::max_slots;++slot)
                if(slot<gridDim.y) // incumbent roles: weight src0, partial src1, accumulator +0-seeded
                    asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(current) : "v"(slot_weight[slot]), "v"(dots[slot]));
        }
        if(written) t.accumulation[out]=current;
        const float value=written?current:t.accumulation[out];
        if(sm::fails_commit(__float_as_uint(value),t.bf16_commit)) atomicOr(&t.tickets[sm::nonfinite_word(hidden)],1U);
    }
    __threadfence(); // the merging lanes release the accumulation and the flag
    __syncthreads();
    if(threadIdx.x==0) {
        t.tickets[blockIdx.x]=0U; // every arrival of this tile is in
        __threadfence(); // release the accumulation and the nonfinite flag
        last=sm::last_arrival(atomicAdd(&t.tickets[sm::tile_done_word(hidden)],1U),gridDim.x)?1U:0U;
    }
    __syncthreads();
    if(last==0U) return;
    __threadfence(); // acquire: every tile's accumulation is visible
    if(threadIdx.x==0) {
        flagged=*static_cast<volatile unsigned*>(&t.tickets[sm::nonfinite_word(hidden)]);
        initial=*static_cast<volatile unsigned*>(status)|(flagged!=0U?sm::nonfinite_status:0U);
    }
    __syncthreads();
    if(initial==0U)
        for(unsigned out=threadIdx.x;out<hidden;out+=blockDim.x) {
            const float v=t.accumulation[out];
            if(t.output_bf16) static_cast<std::uint16_t*>(t.output)[out]=sm::bf16_rne(__float_as_uint(v));
            else static_cast<float*>(t.output)[out]=v;
        }
    if(threadIdx.x==0) {
        if(flagged!=0U) atomicOr(status,sm::nonfinite_status);
        merge_deferred_moe_first_error(*static_cast<DeferredMoeFirstError*>(t.record),initial,
            static_cast<DeferredMoeDomain>(t.domain));
        t.tickets[sm::tile_done_word(hidden)]=0U;
        t.tickets[sm::nonfinite_word(hidden)]=0U;
    }
}
template<bool Q51>
__global__ void down_rawdots(const unsigned char* weights,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts,SlotMergeTail tail) {
    down_rawdots_rows<Q51>(weights,routes,codes,deltas,sums,rawdots,status,aggregate,hidden,width,experts);
    slot_merge_epilogue(tail,rawdots,routes,status,hidden,experts);
}
__global__ void down_rawdots_q20(const unsigned char* weights,const unsigned* routes,
    const signed char* codes,const float* deltas,const int* sums,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts,SlotMergeTail tail) {
    down_rawdots_q20_rows(weights,routes,codes,deltas,sums,rawdots,status,aggregate,hidden,width,experts);
    slot_merge_epilogue(tail,rawdots,routes,status,hidden,experts);
}
template<std::uint32_t T>
__global__ void down_rawdots_iq(const unsigned char* weights,const unsigned* routes,
    const signed char* codes,const float* deltas,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts,SlotMergeTail tail) {
    down_rawdots_iq_rows<T>(weights,routes,codes,deltas,rawdots,status,aggregate,hidden,width,experts);
    slot_merge_epilogue(tail,rawdots,routes,status,hidden,experts);
}
void down_admit(const DownRequest& request,const DownBindings& b,hipStream_t stream) {
    validate_down(request,b);
    if(!stream || stream==hipStreamLegacy || stream==hipStreamPerThread)
        throw std::invalid_argument("A8 down requires explicitly owned eager stream");
    const auto* context=current_hip_launch_context();
    if(context && (context->stream!=stream || context->graph_capture || context->status.arena_base ||
        context->arguments.memory.arena_base))
        throw std::invalid_argument("A8 down rejects graph or foreign launch context");
    hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
    hip_check(hipStreamIsCapturing(stream,&capture),"A8 down capture query");
    if(capture!=hipStreamCaptureStatusNone && !request.allow_graph_capture)
        throw std::invalid_argument("A8 down rejects capture before enqueue");
    hip_check(hipPeekAtLastError(),"A8 down pre-enqueue stale error");
}
}
void enqueue_down_activation_quantize(const DownRequest& r,const DownBindings& b,hipStream_t stream) {
    down_admit(r,b,stream);
    const dim3 grid((r.shape.intermediate/32U+7U)/8U,r.shape.top_k);
    if(r.swiglu_limit!=moe::kSwigluNoClamp)
        STRIX_HIP_LAUNCH(Wave32, down_activation_quantize_clamped<<<grid,256,0,stream>>>(
            reinterpret_cast<float*>(b.intermediates.address),reinterpret_cast<const unsigned*>(b.routes.address),
            reinterpret_cast<signed char*>(b.codes.address),reinterpret_cast<float*>(b.deltas.address),
            reinterpret_cast<int*>(b.sums.address),reinterpret_cast<unsigned*>(b.status.address),
            reinterpret_cast<unsigned*>(b.aggregate_status.address),r.shape.intermediate,r.shape.experts,r.swiglu_limit));
    else
        STRIX_HIP_LAUNCH(Wave32, down_activation_quantize<<<grid,256,0,stream>>>(
            reinterpret_cast<float*>(b.intermediates.address),reinterpret_cast<const unsigned*>(b.routes.address),
            reinterpret_cast<signed char*>(b.codes.address),reinterpret_cast<float*>(b.deltas.address),
            reinterpret_cast<int*>(b.sums.address),reinterpret_cast<unsigned*>(b.status.address),
            reinterpret_cast<unsigned*>(b.aggregate_status.address),r.shape.intermediate,r.shape.experts));
    hip_check(hipGetLastError(),"A8 down activation/quantization enqueue");
}
void enqueue_down_rawdots(const DownRequest& r,const DownBindings& b,const SlotMergeTail& tail,hipStream_t stream) {
    down_admit(r,b,stream);
    if(tail.tickets) {
        hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
        hip_check(hipStreamIsCapturing(stream,&capture),"A8 down slot-merge capture query");
        if(capture!=hipStreamCaptureStatusNone)
            throw std::invalid_argument("A8 down slot-merge tail rejects capture before enqueue");
    }
    if(tail.tickets && (!tail.route_weights || !tail.accumulation || !tail.output || !tail.record ||
        r.shape.hidden%strix::moe_slot_merge::tile_rows!=0U || r.shape.top_k>strix::moe_slot_merge::max_slots))
        throw std::invalid_argument("A8 down slot-merge tail requires weights, accumulation, output, record, H % 64 == 0, K <= 16");
    const WeightOperand down_op = resolved_down_operand(r);
    if(down_op==WeightOperand::int4_g128) {
        if(tail.tickets) throw std::invalid_argument("A8 down slot-merge tail is not bound for int4_g128 rawdots");
        STRIX_HIP_LAUNCH(Wave32, down_rawdots_int4_g128<<<dim3(r.shape.hidden/32U,r.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.weights.address),reinterpret_cast<const unsigned*>(b.routes.address),
            reinterpret_cast<const signed char*>(b.codes.address),reinterpret_cast<const float*>(b.deltas.address),
            reinterpret_cast<const int*>(b.sums.address),reinterpret_cast<float*>(b.rawdots.address),
            reinterpret_cast<unsigned*>(b.status.address),reinterpret_cast<unsigned*>(b.aggregate_status.address),
            r.shape.hidden,r.shape.intermediate,r.shape.experts));
    } else if(down_op==WeightOperand::q4_k || down_op==WeightOperand::q6_k) {
        if(tail.tickets) throw std::invalid_argument("A8 down slot-merge tail is not bound for the K-quant (Q4_K / Q6_K) rawdots");
        const auto kq=[&]<std::uint32_t T>() {
            STRIX_HIP_LAUNCH(Wave32, down_rawdots_kq<T><<<dim3(r.shape.hidden/32U,r.shape.top_k),256,0,stream>>>(
                reinterpret_cast<const unsigned char*>(b.weights.address),reinterpret_cast<const unsigned*>(b.routes.address),
                reinterpret_cast<const signed char*>(b.codes.address),reinterpret_cast<const float*>(b.deltas.address),
                reinterpret_cast<const int*>(b.sums.address),reinterpret_cast<float*>(b.rawdots.address),
                reinterpret_cast<unsigned*>(b.status.address),reinterpret_cast<unsigned*>(b.aggregate_status.address),
                r.shape.hidden,r.shape.intermediate,r.shape.experts));
        };
        if(down_op==WeightOperand::q4_k) kq.template operator()<12U>(); else kq.template operator()<14U>();
    } else if(down_op==WeightOperand::iq4_nl) {
        STRIX_HIP_LAUNCH(Wave32, down_rawdots_iq<gsq_a8::type_iq4_nl><<<dim3(r.shape.hidden/64U,r.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.weights.address),reinterpret_cast<const unsigned*>(b.routes.address),
            reinterpret_cast<const signed char*>(b.codes.address),reinterpret_cast<const float*>(b.deltas.address),
            reinterpret_cast<float*>(b.rawdots.address),
            reinterpret_cast<unsigned*>(b.status.address),reinterpret_cast<unsigned*>(b.aggregate_status.address),
            r.shape.hidden,r.shape.intermediate,r.shape.experts,tail));
    } else if(down_op==WeightOperand::q2_0) {
        STRIX_HIP_LAUNCH(Wave32, down_rawdots_q20<<<dim3(r.shape.hidden/64U,r.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.weights.address),reinterpret_cast<const unsigned*>(b.routes.address),
            reinterpret_cast<const signed char*>(b.codes.address),reinterpret_cast<const float*>(b.deltas.address),
            reinterpret_cast<const int*>(b.sums.address),reinterpret_cast<float*>(b.rawdots.address),
            reinterpret_cast<unsigned*>(b.status.address),reinterpret_cast<unsigned*>(b.aggregate_status.address),
            r.shape.hidden,r.shape.intermediate,r.shape.experts,tail));
    } else if(down_op==WeightOperand::q5_1) {
        STRIX_HIP_LAUNCH(Wave32, down_rawdots<true><<<dim3(r.shape.hidden/64U,r.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.weights.address),reinterpret_cast<const unsigned*>(b.routes.address),
            reinterpret_cast<const signed char*>(b.codes.address),reinterpret_cast<const float*>(b.deltas.address),
            reinterpret_cast<const int*>(b.sums.address),reinterpret_cast<float*>(b.rawdots.address),
            reinterpret_cast<unsigned*>(b.status.address),reinterpret_cast<unsigned*>(b.aggregate_status.address),
            r.shape.hidden,r.shape.intermediate,r.shape.experts,tail));
    } else {
        STRIX_HIP_LAUNCH(Wave32, down_rawdots<false><<<dim3(r.shape.hidden/64U,r.shape.top_k),256,0,stream>>>(
            reinterpret_cast<const unsigned char*>(b.weights.address),reinterpret_cast<const unsigned*>(b.routes.address),
            reinterpret_cast<const signed char*>(b.codes.address),reinterpret_cast<const float*>(b.deltas.address),
            reinterpret_cast<const int*>(b.sums.address),reinterpret_cast<float*>(b.rawdots.address),
            reinterpret_cast<unsigned*>(b.status.address),reinterpret_cast<unsigned*>(b.aggregate_status.address),
            r.shape.hidden,r.shape.intermediate,r.shape.experts,tail));
    }
    hip_check(hipGetLastError(),"A8 down integer rawdot enqueue");
}
void enqueue_down_rawdots(const DownRequest& r,const DownBindings& b,hipStream_t stream) {
    enqueue_down_rawdots(r,b,SlotMergeTail{},stream);
}

// ---- Union rows form (strix/moe/expert_union.hpp): a verify window of R <= 8 rows reads each distinct expert ONCE. ----
// Every kernel below runs, per (row, slot, output), the instruction sequence of its C1 counterpart above (quantize_row,
// project's Q4_K term chain, down_activation_body, down_rawdots_kq's staged chain): outputs are bitwise those of R C1
// calls (tests/hip_moe_a8_union_tests.hip). Only the weight reads (one per distinct expert) and the launches (5 per window
// instead of 5 per row) change.
namespace {
namespace grouped = strix::moe_core::expert_batch_decode;

// quantize, one CTA per row (row r at input + r * hidden values; codes / deltas / sums at the row's C1 extent).
template<bool Bf16>
__global__ void quantize_rows(const void* input,unsigned hidden,signed char* codes,float* deltas,int* sums,unsigned* status) {
    __shared__ unsigned initial_status;
    if(threadIdx.x==0) initial_status=*status;
    __syncthreads();
    const unsigned r=blockIdx.x;
    const auto* row=static_cast<const unsigned char*>(input)+static_cast<unsigned long long>(r)*hidden*(Bf16?2U:4U);
    const unsigned bad=quantize_row<Bf16>(row,hidden,codes+static_cast<unsigned long long>(r)*hidden,
        deltas+static_cast<unsigned long long>(r)*(hidden/32U),sums+static_cast<unsigned long long>(r)*(hidden/32U),initial_status);
    if(bad!=0 && threadIdx.x==0) atomicOr(status,bad);
}
// project (Q4_K gate / up) of every plan entry: the entry's weight row is staged once, then each row that chose the expert
// runs project's chain (blocks ascending, acc = acc + q4k_pair_term, xor2 / xor4 tree) on its own codes.
template<class Plan>
__global__ __launch_bounds__(256) void project_union(const unsigned char* gate,const unsigned char* up,Plan plan,
    const signed char* codes,const float* deltas,const int* sums,const unsigned* status,
    float* output,unsigned hidden,unsigned rows,unsigned top_k) {
    __shared__ __align__(16) signed char local_codes[c1_max_rows];
    __shared__ __align__(16) float local_deltas[c1_max_rows/32U];
    __shared__ __align__(16) int local_sums[c1_max_rows/32U];
    if(*status!=0) return;
    const auto tile = grouped::tile(plan, blockIdx.z);
    if (tile.count == 0U) return;
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned which=blockIdx.y,blocks=hidden/256U;
    constexpr unsigned max_blocks=c1_max_rows/256U;
    const auto* weights=(which==0?gate:up)+(static_cast<unsigned long long>(tile.expert)*rows+row)*blocks*144U;
    Q4kLane staged[max_blocks];
#pragma unroll
    for(unsigned i=0;i<max_blocks;++i) {
        const auto* packed=weights+min(i,blocks-1U)*144U;
        staged[i].hd=*reinterpret_cast<const uint4*>(packed);
        staged[i].q=*reinterpret_cast<const uint4*>(packed+16U+c*16U);
    }
    const unsigned long long out_row=2ULL*top_k*rows;
    for (unsigned job = 0; job < tile.count; ++job) {
        unsigned r, slot;
        if (!tile.assignment(job, r, slot)) continue;
        __syncthreads();
        const unsigned long long at=static_cast<unsigned long long>(r)*hidden;
        for(unsigned i=threadIdx.x;i<hidden;i+=256U) local_codes[i]=codes[at+i];
        for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U) {local_deltas[i]=deltas[at/32U+i];local_sums[i]=sums[at/32U+i];}
        __syncthreads();
        float acc=0.0F;
#pragma unroll
        for(unsigned block=0;block<max_blocks;++block) if(block<blocks) {
            const int4 a0=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+h*16U);
            const int4 a1=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+32U+h*16U);
            const float paired=q4k_pair_term(staged[block].hd,staged[block].q,a0,a1,p,block,local_deltas,local_sums);
            acc=acc+paired;
        }
        acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
        acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
        if(c==0) output[static_cast<unsigned long long>(r)*out_row+(slot*2U+which)*rows+row]=acc;
    }
}
// project_int4_g128 of every union plan entry: each distinct expert's weight row is staged once in registers
// (6 SubGroups = 30 VGPRs for hidden <= 1536), then every assigned row runs the exact project_int4_g128 chain.
template<class Plan>
__global__ __launch_bounds__(256) void project_union_int4_g128(const unsigned char* gate,const unsigned char* up,Plan plan,
    const signed char* codes,const float* deltas,const int* sums,const unsigned* status,
    float* output,unsigned hidden,unsigned rows,unsigned top_k) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    __shared__ __align__(16) signed char local_codes[c1_max_rows];
    __shared__ __align__(16) float local_deltas[c1_max_rows/32U];
    __shared__ __align__(16) int local_sums[c1_max_rows/32U];
    if(*status!=0) return;
    const auto tile = grouped::tile(plan, blockIdx.z);
    if (tile.count == 0U) return;
    const unsigned lane=threadIdx.x&31U,c=lane&7U,half=c>>2U,sub=c&3U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned which=blockIdx.y,groups128=hidden/g128::kGroupSize;
    constexpr unsigned max_pairs=c1_max_rows/(2U*g128::kGroupSize);
    const auto* weights=(which==0?gate:up)+(static_cast<unsigned long long>(tile.expert)*rows+row)*groups128*g128::kBlockBytes;
    g128::SubGroup staged[max_pairs];
#pragma unroll
    for(unsigned i=0;i<max_pairs;++i) {
        const unsigned g128_idx=min(2U*i+half,groups128-1U);
        staged[i]=g128::load_subgroup(weights+g128_idx*g128::kBlockBytes,sub);
    }
    const unsigned long long out_row=2ULL*top_k*rows;
    for (unsigned job = 0; job < tile.count; ++job) {
        unsigned r, slot;
        if (!tile.assignment(job, r, slot)) continue;
        __syncthreads();
        const unsigned long long at=static_cast<unsigned long long>(r)*hidden;
        for(unsigned i=threadIdx.x;i<hidden;i+=256U) local_codes[i]=codes[at+i];
        for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U) {local_deltas[i]=deltas[at/32U+i];local_sums[i]=sums[at/32U+i];}
        __syncthreads();
        float acc=0.0F;
#pragma unroll
        for(unsigned i=0;i<max_pairs;++i) {
            const unsigned g128_idx=2U*i+half;
            if(g128_idx<groups128) {
                const unsigned g32=g128_idx*4U+sub;
                const float term=g128::group_term_quad(staged[i],reinterpret_cast<const int*>(local_codes+g32*32U),
                    local_sums[g32],local_deltas[g32]);
                acc=acc+term;
            }
        }
        acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
        if(c==0) output[static_cast<unsigned long long>(r)*out_row+(slot*2U+which)*rows+row]=acc;
    }
}
// Range-filtered compact plan builder for EP2 expert-ID sharding: validates every route against [0, total_experts)
// (fail-closed on out-of-range or duplicate within a row), then delegates to grouped::build_compact over
// [routes.first, routes.end) with out.expert_base = routes.first so emitted tile experts are rank-local [0, end-first).
template<unsigned Experts, unsigned Threads, unsigned InvalidRoute>
__global__ __launch_bounds__(Threads) void checked_compact_tiles_range(
    grouped::CompactRoutes routes, grouped::CompactOutput out, unsigned total_experts, unsigned* status) {
    __shared__ unsigned invalid;
    if (threadIdx.x == 0U) invalid = 0U;
    __syncthreads();
    for (unsigned a = threadIdx.x; a < routes.assignments; a += Threads)
        if (!grouped::valid_route_assignment(routes.ids, a, routes.top_k, 0U, total_experts))
            atomicOr(&invalid, InvalidRoute);
    __syncthreads();
    if (invalid != 0U) {
        if (threadIdx.x == 0U) {
            *out.count = 0U;
            out.begins[0] = 0U;
            atomicOr(status, invalid);
        }
        return;
    }
    grouped::build_compact<Experts, Threads>(routes, out);
}
// Range-filtered row-mask plan builder for EP2 expert-ID sharding: validates all routes in [0, total_experts),
// emits entries only for experts in [expert_first, expert_end) with rank-local index (expert - expert_first).
template<unsigned InvalidRoute>
__global__ __launch_bounds__(grouped::row_mask::max_assignments)
void row_mask_tiles_range(const unsigned* ids, unsigned rows, unsigned top_k, unsigned total_experts,
                          unsigned expert_first, unsigned expert_end,
                          grouped::row_mask::Plan* plan, unsigned* status) {
    namespace rm = grouped::row_mask;
    __shared__ unsigned firsts[rm::max_assignments], offsets[rm::max_assignments], invalid;
    __shared__ rm::Entry entries[rm::max_assignments];
    const unsigned tid = threadIdx.x, assignments = rows * top_k;
    if (tid == 0U) invalid = 0U;
    __syncthreads();
    if (tid < assignments && !grouped::valid_route_assignment(ids, tid, top_k, 0U, total_experts))
        atomicOr(&invalid, InvalidRoute);
    __syncthreads();
    if (invalid != 0U) {
        if (tid == 0U) {
            plan->header = {0U, rows, top_k, 0U};
            atomicOr(status, invalid);
        }
        return;
    }
    entries[tid].expert = 0U;
    for (unsigned r = 0; r < rm::max_rows; ++r) entries[tid].slot[r] = rm::no_slot;
    const bool owned = tid < assignments && ids[tid] >= expert_first && ids[tid] < expert_end;
    unsigned first = tid;
    firsts[tid] = 0U;
    if (owned) {
        for (unsigned a = 0; a < tid; ++a) {
            if (ids[a] != ids[tid]) continue;
            first = a;
            break;
        }
        firsts[tid] = first == tid ? 1U : 0U;
    }
    __syncthreads();
    unsigned prefix = 0U;
    if (tid < assignments) {
        for (unsigned a = 0; a < tid; ++a) prefix += firsts[a];
        offsets[tid] = prefix;
    }
    __syncthreads();
    if (owned) {
        auto& entry = entries[offsets[first]];
        if (first == tid) entry.expert = ids[tid] - expert_first;
        entry.slot[tid / top_k] = static_cast<std::uint8_t>(tid % top_k);
    }
    if (tid == assignments - 1U) plan->header = {prefix + firsts[tid], rows, top_k, 0U};
    __syncthreads();
    plan->entries[tid] = entries[tid];
}
// down_activation_body for row blockIdx.z at its C1 extents.
template<bool Clamp>
__global__ void down_activation_rows(float* intermediates,const unsigned* routes,signed char* codes,float* deltas,int* sums,
    unsigned* status,unsigned* aggregate,unsigned width,unsigned experts,unsigned top_k,float limit) {
    const unsigned long long r=blockIdx.z,k=top_k;
    down_activation_body<Clamp>(intermediates+r*k*2ULL*width,routes+r*k,codes+r*k*width,deltas+r*k*(width/32U),
        sums+r*k*(width/32U),status,aggregate,width,experts,limit);
}
// Range-filtered down_activation_rows for EP2: validates global route against total_experts, skips peer-owned slots.
template<bool Clamp>
__global__ void down_activation_rows_range(float* intermediates,const unsigned* routes,signed char* codes,float* deltas,int* sums,
    unsigned* status,unsigned* aggregate,unsigned width,unsigned total_experts,unsigned expert_first,unsigned expert_end,
    unsigned top_k,float limit) {
    if(*status!=0U) return;
    const unsigned long long r=blockIdx.z,k=top_k;
    const unsigned slot=blockIdx.y;
    const unsigned e=routes[r*k+slot];
    if(e>=total_experts) {if(threadIdx.x==0U) down_error(status,aggregate,down_invalid_route);return;}
    if(e<expert_first || e>=expert_end) return;
    down_activation_body<Clamp>(intermediates+r*k*2ULL*width,routes+r*k,codes+r*k*width,deltas+r*k*(width/32U),
        sums+r*k*(width/32U),status,aggregate,width,total_experts,limit);
}
__device__ __forceinline__ float ep2_combine_bf16(float x) {
    const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, x);
    if ((bits & 0x7f800000U) == 0x7f800000U && (bits & 0x7fffffU)) return x;
    return __builtin_bit_cast(float, (bits + 0x7fffU + ((bits >> 16U) & 1U)) & 0xffff0000U);
}
// Owned-slot masked BF16-steps combine for EP2: matches moe_core::combine_body<CombineForm::bf16_steps> on owned slots.
template<bool RoundEo>
__global__ void combine_owned_slots_bf16_kernel(const float* w, const float* eo, const unsigned* routes, float* y,
                                                unsigned top_k, unsigned width,
                                                unsigned expert_first, unsigned expert_end) {
    const unsigned r = blockIdx.y, d = blockIdx.x * 256U + threadIdx.x;
    if (d >= width) return;
    float acc = 0.0F;
    for (unsigned k = 0U; k < top_k; ++k) {
        const std::size_t slot = static_cast<std::size_t>(r) * top_k + k;
        const unsigned e = routes[slot];
        if (e < expert_first || e >= expert_end) continue;
        const std::size_t at = slot * width + d;
        const float v = RoundEo ? ep2_combine_bf16(eo[at]) : eo[at];
        const float term = w == nullptr ? v : ep2_combine_bf16(v * w[slot]);
        acc = ep2_combine_bf16(acc + term);
    }
    y[static_cast<std::size_t>(r) * width + d] = acc;
}
void validate_expert_range(const ExpertRange& range, unsigned local_experts) {
    if (!range.active()) return;
    if (range.total_experts == 0U || range.total_experts > max_experts ||
        range.first >= range.end || range.end > range.total_experts ||
        (range.end - range.first) != local_experts)
        throw std::invalid_argument("A8 union expert range invalid for local expert count");
}
// down_rawdots_kq of every plan entry: weights staged once, then each row that chose the expert runs the staged chain on
// the codes of its (row, slot).
template<std::uint32_t T, class Plan>
__global__ __launch_bounds__(256) void down_rawdots_kq_union(const unsigned char* weights,Plan plan,
    const signed char* codes,const float* deltas,const int* sums,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts,unsigned top_k) {
    static_assert(T==12U || T==14U);
    __shared__ __align__(16) signed char local_codes[c1_max_rows];
    __shared__ __align__(16) float local_deltas[c1_max_rows/32U];
    __shared__ __align__(16) int local_sums[c1_max_rows/32U];
    if(*status!=0) return;
    const auto tile = grouped::tile(plan, blockIdx.y);
    if (tile.count == 0U) return;
    const unsigned expert = tile.expert;
    if(expert>=experts) {if(threadIdx.x==0) down_error(status,aggregate,down_invalid_route);return;}
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U,blocks=width/256U;
    constexpr unsigned block_bytes=T==12U?144U:210U,max_blocks=c1_max_rows/256U;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*blocks*block_bytes;
    using Lane=std::conditional_t<T==12U,Q4kLane,Q6kLane>;
    Lane staged[max_blocks];
#pragma unroll
    for(unsigned i=0;i<max_blocks;++i) {
        const auto* packed=row_weights+min(i,blocks-1U)*block_bytes;
        if constexpr(T==12U) {staged[i].hd=*reinterpret_cast<const uint4*>(packed);staged[i].q=*reinterpret_cast<const uint4*>(packed+16U+c*16U);}
        else staged[i]=q6k_lane_load(packed,p,h);
    }
    for (unsigned job = 0; job < tile.count; ++job) {
        unsigned r, slot;
        if (!tile.assignment(job, r, slot)) continue;
        const unsigned long long rs=static_cast<unsigned long long>(r)*top_k+slot;
        __syncthreads();
        for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
            *reinterpret_cast<int4*>(local_codes+i)=*reinterpret_cast<const int4*>(codes+rs*width+i);
        for(unsigned i=threadIdx.x;i<width/32U;i+=256U) {local_deltas[i]=deltas[rs*(width/32U)+i];local_sums[i]=sums[rs*(width/32U)+i];}
        __syncthreads();
        float acc=0.0F;
#pragma unroll
        for(unsigned block=0;block<max_blocks;++block) if(block<blocks) {
            const int4 a0=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+h*16U);
            const int4 a1=*reinterpret_cast<const int4*>(local_codes+block*256U+p*64U+32U+h*16U);
            float paired;
            if constexpr(T==12U) paired=q4k_pair_term(staged[block].hd,staged[block].q,a0,a1,p,block,local_deltas,local_sums);
            else paired=q6k_pair_term(staged[block],a0,a1,p,block,local_deltas);
            acc=acc+paired;
        }
        acc=acc+strix::hip_wave32_dpp::xor32(acc, 2);
        acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
        if(c==0) rawdots[rs*hidden+row]=acc;
    }
}
// down_rawdots_int4_g128 of every union plan entry: weight row staged once, bitwise identical to R x down_rawdots_int4_g128.
template<class Plan>
__global__ __launch_bounds__(256) void down_rawdots_int4_g128_union(const unsigned char* weights,Plan plan,
    const signed char* codes,const float* deltas,const int* sums,float* rawdots,
    unsigned* status,unsigned* aggregate,unsigned hidden,unsigned width,unsigned experts,unsigned top_k) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    __shared__ __align__(16) signed char local_codes[c1_max_rows];
    __shared__ __align__(16) float local_deltas[c1_max_rows/32U];
    __shared__ __align__(16) int local_sums[c1_max_rows/32U];
    if(*status!=0) return;
    const auto tile = grouped::tile(plan, blockIdx.y);
    if (tile.count == 0U) return;
    const unsigned expert = tile.expert;
    if(expert>=experts) {if(threadIdx.x==0) down_error(status,aggregate,down_invalid_route);return;}
    const unsigned lane=threadIdx.x&31U,c=lane&7U,half=c>>2U,sub=c&3U;
    const unsigned row=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U;
    const unsigned groups128=width/g128::kGroupSize;
    constexpr unsigned max_pairs=c1_max_rows/(2U*g128::kGroupSize);
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*groups128*g128::kBlockBytes;
    g128::SubGroup staged[max_pairs];
#pragma unroll
    for(unsigned i=0;i<max_pairs;++i) {
        const unsigned g128_idx=min(2U*i+half,groups128-1U);
        staged[i]=g128::load_subgroup(row_weights+g128_idx*g128::kBlockBytes,sub);
    }
    for (unsigned job = 0; job < tile.count; ++job) {
        unsigned r, slot;
        if (!tile.assignment(job, r, slot)) continue;
        const unsigned long long rs=static_cast<unsigned long long>(r)*top_k+slot;
        __syncthreads();
        for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
            *reinterpret_cast<int4*>(local_codes+i)=*reinterpret_cast<const int4*>(codes+rs*width+i);
        for(unsigned i=threadIdx.x;i<width/32U;i+=256U) {local_deltas[i]=deltas[rs*(width/32U)+i];local_sums[i]=sums[rs*(width/32U)+i];}
        __syncthreads();
        float acc=0.0F;
#pragma unroll
        for(unsigned i=0;i<max_pairs;++i) {
            const unsigned g128_idx=2U*i+half;
            if(g128_idx<groups128) {
                const unsigned g32=g128_idx*4U+sub;
                const float term=g128::group_term_quad(staged[i],reinterpret_cast<const int*>(local_codes+g32*32U),
                    local_sums[g32],local_deltas[g32]);
                acc=acc+term;
            }
        }
        acc=acc+strix::hip_wave32_dpp::xor32(acc, 4);
        if(c==0) rawdots[rs*hidden+row]=acc;
    }
}
// ---- Slow FP32 BASE reference kernels on Chunk<Format::int4_g128> (exact_dequant, no FMA) ----
template<bool Bf16>
__global__ void int4_g128_fp32_ref_gate_up_swiglu(const void* input,const std::uint8_t* gate,const std::uint8_t* up,
    const std::uint32_t* routes,float* act_scratch,std::uint32_t* status,
    unsigned hidden,unsigned intermediate,unsigned experts,unsigned top_k,float swiglu_limit) {
    namespace wd = strix::core::weight_decode;
    using ChunkG128 = wd::Chunk<strix::weight::DecoderFormat::int4_g128>;
    const unsigned i=blockIdx.x*256U+threadIdx.x;
    const unsigned slot=blockIdx.y,r=blockIdx.z;
    if(i>=intermediate) return;
    const unsigned rs=r*top_k+slot;
    const unsigned e=routes[rs];
    if(e>=experts) {
        if(status) atomicOr(status,invalid_route);
        act_scratch[static_cast<unsigned long long>(rs)*intermediate+i]=__uint_as_float(0x7FC00000U);
        return;
    }
    const std::size_t row_bytes=strix::weight::int4_g128::row_block_bytes(hidden);
    const std::uint8_t* g_row=gate+(static_cast<std::size_t>(e)*intermediate+i)*row_bytes;
    const std::uint8_t* u_row=up+(static_cast<std::size_t>(e)*intermediate+i)*row_bytes;
    const unsigned long long x_off=static_cast<unsigned long long>(r)*hidden;
    float g=0.0F,u=0.0F;
    for(unsigned c=0;c<hidden;c+=16U) {
        const ChunkG128 cg(g_row,c);
        const ChunkG128 cu(u_row,c);
#pragma unroll
        for(unsigned j=0;j<16U;++j) {
            float xv;
            if constexpr(Bf16) {
                const auto bits=static_cast<const std::uint16_t*>(input)[x_off+c+j];
                xv=__uint_as_float(static_cast<unsigned>(bits)<<16U);
            } else {
                xv=static_cast<const float*>(input)[x_off+c+j];
            }
            g=g+cg.at(j)*xv;
            u=u+cu.at(j)*xv;
        }
    }
    act_scratch[static_cast<unsigned long long>(rs)*intermediate+i]=
        strix::moe::declared_math::swiglu_clamped(g,u,swiglu_limit);
}
__global__ void int4_g128_fp32_ref_down(const float* act_scratch,const std::uint8_t* down,const std::uint32_t* routes,
    float* rawdots,std::uint32_t* status,unsigned hidden,unsigned intermediate,unsigned experts,unsigned top_k) {
    namespace wd = strix::core::weight_decode;
    using ChunkG128 = wd::Chunk<strix::weight::DecoderFormat::int4_g128>;
    const unsigned j=blockIdx.x*256U+threadIdx.x;
    const unsigned slot=blockIdx.y,r=blockIdx.z;
    if(j>=hidden) return;
    const unsigned rs=r*top_k+slot;
    if(status && *status!=0U) {
        rawdots[static_cast<unsigned long long>(rs)*hidden+j]=__uint_as_float(0x7FC00000U);
        return;
    }
    const unsigned e=routes[rs];
    if(e>=experts) {
        if(status) atomicOr(status,invalid_route);
        rawdots[static_cast<unsigned long long>(rs)*hidden+j]=__uint_as_float(0x7FC00000U);
        return;
    }
    const std::size_t row_bytes=strix::weight::int4_g128::row_block_bytes(intermediate);
    const std::uint8_t* d_row=down+(static_cast<std::size_t>(e)*hidden+j)*row_bytes;
    const float* act=act_scratch+static_cast<unsigned long long>(rs)*intermediate;
    float y=0.0F;
    for(unsigned c=0;c<intermediate;c+=16U) {
        const ChunkG128 cd(d_row,c);
#pragma unroll
        for(unsigned k=0;k<16U;++k) {
            y=y+cd.at(k)*act[c+k];
        }
    }
    rawdots[static_cast<unsigned long long>(rs)*hidden+j]=y;
}
__global__ void int4_g128_fp32_ref_combine(const float* rawdots,const float* route_weights,float* combined,
    const std::uint32_t* status,unsigned hidden,unsigned top_k) {
    const unsigned j=blockIdx.x*256U+threadIdx.x,r=blockIdx.y;
    if(j>=hidden) return;
    if(status && *status!=0U) {
        combined[static_cast<unsigned long long>(r)*hidden+j]=__uint_as_float(0x7FC00000U);
        return;
    }
    float out=0.0F;
    for(unsigned k=0;k<top_k;++k) {
        const unsigned rs=r*top_k+k;
        out=out+route_weights[rs]*rawdots[static_cast<unsigned long long>(rs)*hidden+j];
    }
    combined[static_cast<unsigned long long>(r)*hidden+j]=out;
}
DownBindings union_row0(const DownBindings& b,std::uint32_t rows) {
    DownBindings row=b;
    for(auto* v:{&row.intermediates,&row.routes,&row.codes,&row.deltas,&row.sums,&row.rawdots}) v->bytes/=rows;
    return row;
}
} // namespace
void enqueue_probe_union(const Request& request,const Bindings& b,DeviceBytes plan,hipStream_t stream,
                         UnionPlanLayout layout,ExpertRange range) {
    validate_union(request,b,plan,layout);
    validate_expert_range(range,request.shape.experts);
    hip_check(hipPeekAtLastError(),"Q4K A8 union pre-enqueue stale error");
    const unsigned rows=request.shape.logical_rows,top_k=request.shape.top_k,hidden=request.shape.hidden;
    auto* status=reinterpret_cast<unsigned*>(b.status.address);
    auto* plan_words=reinterpret_cast<unsigned*>(plan.address);
    auto* mask_plan=reinterpret_cast<grouped::row_mask::Plan*>(plan.address);
    auto* codes=reinterpret_cast<signed char*>(b.codes.address);auto* deltas=reinterpret_cast<float*>(b.deltas.address);
    auto* sums=reinterpret_cast<int*>(b.sums.address);
    const auto* ids = reinterpret_cast<const unsigned*>(b.routes.address);
    const bool compact = layout == UnionPlanLayout::compact;
    grouped::CompactOutput compact_plan{};
    if (compact) {
        compact_plan = grouped::compact_tile_output(plan_words, rows, top_k, request.shape.experts);
        if (range.active()) {
            const grouped::CompactRoutes routes{ids, nullptr, rows * top_k, top_k, range.first, range.end};
            compact_plan.expert_base = range.first;
            STRIX_HIP_LAUNCH(Wave32, checked_compact_tiles_range<max_experts, max_experts, invalid_route>
                <<<1U, max_experts, 0, stream>>>(routes, compact_plan, range.total_experts, status));
        } else {
            const grouped::CompactRoutes routes{ids, nullptr, rows * top_k, top_k, 0U, request.shape.experts};
            STRIX_HIP_LAUNCH(Wave32, grouped::checked_compact_tiles<max_experts, max_experts, invalid_route>
                <<<1U, max_experts, 0, stream>>>(routes, compact_plan, status));
        }
    } else if (range.active()) {
        STRIX_HIP_LAUNCH(Wave32, row_mask_tiles_range<invalid_route><<<1U, grouped::row_mask::max_assignments, 0, stream>>>(
            ids, rows, top_k, range.total_experts, range.first, range.end, mask_plan, status));
    } else {
        STRIX_HIP_LAUNCH(Wave32, grouped::row_mask_tiles<invalid_route><<<1U, grouped::row_mask::max_assignments, 0, stream>>>(
            ids, rows, top_k, request.shape.experts, mask_plan, status));
    }
    hip_check(hipGetLastError(),"Q4K A8 union plan enqueue");
    const void* input=reinterpret_cast<const void*>(b.input.address);
    if(request.input==InputKind::bf16) STRIX_HIP_LAUNCH(Wave32, quantize_rows<true><<<rows,256,0,stream>>>(input,hidden,codes,deltas,sums,status));
    else STRIX_HIP_LAUNCH(Wave32, quantize_rows<false><<<rows,256,0,stream>>>(input,hidden,codes,deltas,sums,status));
    hip_check(hipGetLastError(),"Q4K A8 union quantizer enqueue");
    const WeightOperand gate_op = resolved_gate_operand(request);
    const auto project = [&](auto view, unsigned tiles) {
        if (gate_op == WeightOperand::int4_g128) {
            STRIX_HIP_LAUNCH(Wave32, project_union_int4_g128<decltype(view)><<<dim3(request.shape.rows / 32U, 2U, tiles), 256, 0, stream>>>(
                reinterpret_cast<const unsigned char*>(b.gate.address), reinterpret_cast<const unsigned char*>(b.up.address),
                view, codes, deltas, sums, status, reinterpret_cast<float*>(b.output.address), hidden, request.shape.rows, top_k));
        } else {
            STRIX_HIP_LAUNCH(Wave32, project_union<decltype(view)><<<dim3(request.shape.rows / 32U, 2U, tiles), 256, 0, stream>>>(
                reinterpret_cast<const unsigned char*>(b.gate.address), reinterpret_cast<const unsigned char*>(b.up.address),
                view, codes, deltas, sums, status, reinterpret_cast<float*>(b.output.address), hidden, request.shape.rows, top_k));
        }
    };
    if (compact) project(compact_plan, grouped::tile_capacity(rows, top_k, request.shape.experts));
    else project(static_cast<const grouped::row_mask::Plan*>(mask_plan), rows * top_k);
    hip_check(hipGetLastError(),"Q4K A8 union projection enqueue");
}
void enqueue_down_activation_quantize_union(const DownRequest& r,const DownBindings& b,std::uint32_t rows,DeviceBytes plan,
    hipStream_t stream,UnionPlanLayout layout,ExpertRange range) {
    validate_down_union(r,b,rows,plan,layout);
    validate_expert_range(range,r.shape.experts);
    down_admit(r,union_row0(b,rows),stream);
    const dim3 grid((r.shape.intermediate/32U+7U)/8U,r.shape.top_k,rows);
    const auto go=[&]<bool Clamp>() {
        if (range.active()) {
            STRIX_HIP_LAUNCH(Wave32, down_activation_rows_range<Clamp><<<grid,256,0,stream>>>(
                reinterpret_cast<float*>(b.intermediates.address),reinterpret_cast<const unsigned*>(b.routes.address),
                reinterpret_cast<signed char*>(b.codes.address),reinterpret_cast<float*>(b.deltas.address),
                reinterpret_cast<int*>(b.sums.address),reinterpret_cast<unsigned*>(b.status.address),
                reinterpret_cast<unsigned*>(b.aggregate_status.address),r.shape.intermediate,
                range.total_experts,range.first,range.end,r.shape.top_k,Clamp?r.swiglu_limit:0.0F));
        } else {
            STRIX_HIP_LAUNCH(Wave32, down_activation_rows<Clamp><<<grid,256,0,stream>>>(
                reinterpret_cast<float*>(b.intermediates.address),reinterpret_cast<const unsigned*>(b.routes.address),
                reinterpret_cast<signed char*>(b.codes.address),reinterpret_cast<float*>(b.deltas.address),
                reinterpret_cast<int*>(b.sums.address),reinterpret_cast<unsigned*>(b.status.address),
                reinterpret_cast<unsigned*>(b.aggregate_status.address),r.shape.intermediate,r.shape.experts,r.shape.top_k,
                Clamp?r.swiglu_limit:0.0F));
        }
    };
    if(r.swiglu_limit!=moe::kSwigluNoClamp) go.template operator()<true>(); else go.template operator()<false>();
    hip_check(hipGetLastError(),"A8 down union activation/quantization enqueue");
}
void enqueue_combine_owned_bf16(const float* route_weights, const float* eo, const std::uint32_t* routes, float* y,
                                std::uint32_t rows, std::uint32_t top_k, std::uint32_t width,
                                std::uint32_t expert_first, std::uint32_t expert_end, bool round_eo,
                                hipStream_t stream) {
    if (rows == 0U) return;
    if (!eo || !routes || !y || top_k == 0U || width == 0U || expert_first >= expert_end)
        throw std::invalid_argument("A8 EP2 owned-slot combine bindings invalid");
    const dim3 grid((width + 255U) / 256U, rows);
    if (round_eo) {
        STRIX_HIP_LAUNCH(Wave32, combine_owned_slots_bf16_kernel<true><<<grid, 256, 0, stream>>>(
            route_weights, eo, routes, y, top_k, width, expert_first, expert_end));
    } else {
        STRIX_HIP_LAUNCH(Wave32, combine_owned_slots_bf16_kernel<false><<<grid, 256, 0, stream>>>(
            route_weights, eo, routes, y, top_k, width, expert_first, expert_end));
    }
    hip_check(hipGetLastError(), "A8 EP2 owned-slot combine enqueue");
}
void enqueue_down_rawdots_union(const DownRequest& r,const DownBindings& b,std::uint32_t rows,DeviceBytes plan,
                                hipStream_t stream,UnionPlanLayout layout) {
    validate_down_union(r,b,rows,plan,layout);
    down_admit(r,union_row0(b,rows),stream);
    const auto top_k = r.shape.top_k;
    const WeightOperand down_op = resolved_down_operand(r);
    const auto kq = [&](auto view, unsigned tiles) {
        if (down_op == WeightOperand::int4_g128) {
            STRIX_HIP_LAUNCH(Wave32, down_rawdots_int4_g128_union<decltype(view)><<<dim3(r.shape.hidden / 32U, tiles), 256, 0, stream>>>(
                reinterpret_cast<const unsigned char*>(b.weights.address), view,
                reinterpret_cast<const signed char*>(b.codes.address), reinterpret_cast<const float*>(b.deltas.address),
                reinterpret_cast<const int*>(b.sums.address), reinterpret_cast<float*>(b.rawdots.address),
                reinterpret_cast<unsigned*>(b.status.address), reinterpret_cast<unsigned*>(b.aggregate_status.address),
                r.shape.hidden, r.shape.intermediate, r.shape.experts, top_k));
            return;
        }
        const auto project = [&]<std::uint32_t T>() {
            STRIX_HIP_LAUNCH(Wave32, down_rawdots_kq_union<T, decltype(view)><<<dim3(r.shape.hidden / 32U, tiles), 256, 0, stream>>>(
                reinterpret_cast<const unsigned char*>(b.weights.address), view,
                reinterpret_cast<const signed char*>(b.codes.address), reinterpret_cast<const float*>(b.deltas.address),
                reinterpret_cast<const int*>(b.sums.address), reinterpret_cast<float*>(b.rawdots.address),
                reinterpret_cast<unsigned*>(b.status.address), reinterpret_cast<unsigned*>(b.aggregate_status.address),
                r.shape.hidden, r.shape.intermediate, r.shape.experts, top_k));
        };
        if (down_op == WeightOperand::q4_k) project.template operator()<12U>();
        else project.template operator()<14U>();
    };
    if (layout == UnionPlanLayout::compact) {
        kq(grouped::compact_tile_output(reinterpret_cast<unsigned*>(plan.address), rows, top_k, r.shape.experts),
           grouped::tile_capacity(rows, top_k, r.shape.experts));
    } else {
        kq(reinterpret_cast<const grouped::row_mask::Plan*>(plan.address), rows * top_k);
    }
    hip_check(hipGetLastError(),"A8 down union rawdot enqueue");
}
void enqueue_int4_g128_fp32_reference(const Int4G128Fp32RefShape& s, InputKind input_kind, float swiglu_limit,
                                      const Int4G128Fp32RefBindings& b, hipStream_t stream) {
    if (s.hidden == 0U || s.hidden % weight::int4_g128::kGroupSize != 0U ||
        s.intermediate == 0U || s.intermediate % weight::int4_g128::kGroupSize != 0U ||
        s.experts == 0U || s.top_k == 0U || s.rows == 0U)
        throw std::invalid_argument("int4_g128 FP32 reference: invalid shape (hidden/intermediate must be positive multiples of 128)");
    if (input_kind != InputKind::bf16 && input_kind != InputKind::fp32)
        throw std::invalid_argument("int4_g128 FP32 reference: unsupported input kind");
    if (swiglu_limit != moe::kSwigluNoClamp && (!std::isfinite(swiglu_limit) || !(swiglu_limit > 0.0F)))
        throw std::invalid_argument("int4_g128 FP32 reference: swiglu_limit must be +inf or finite positive");
    if (!b.input || !b.gate || !b.up || !b.down || !b.routes || !b.act_scratch || !b.rawdots ||
        !b.status || (b.combined && !b.route_weights))
        throw std::invalid_argument("int4_g128 FP32 reference: missing required device binding");
    hip_check(hipPeekAtLastError(), "int4_g128 FP32 reference pre-enqueue stale error");
    const dim3 gu_grid((s.intermediate + 255U) / 256U, s.top_k, s.rows);
    if (input_kind == InputKind::bf16) {
        STRIX_HIP_LAUNCH(Wave32, int4_g128_fp32_ref_gate_up_swiglu<true><<<gu_grid, 256, 0, stream>>>(
            b.input, b.gate, b.up, b.routes, b.act_scratch, b.status,
            s.hidden, s.intermediate, s.experts, s.top_k, swiglu_limit));
    } else {
        STRIX_HIP_LAUNCH(Wave32, int4_g128_fp32_ref_gate_up_swiglu<false><<<gu_grid, 256, 0, stream>>>(
            b.input, b.gate, b.up, b.routes, b.act_scratch, b.status,
            s.hidden, s.intermediate, s.experts, s.top_k, swiglu_limit));
    }
    hip_check(hipGetLastError(), "int4_g128 FP32 reference gate/up enqueue");
    const dim3 dn_grid((s.hidden + 255U) / 256U, s.top_k, s.rows);
    STRIX_HIP_LAUNCH(Wave32, int4_g128_fp32_ref_down<<<dn_grid, 256, 0, stream>>>(
        b.act_scratch, b.down, b.routes, b.rawdots, b.status,
        s.hidden, s.intermediate, s.experts, s.top_k));
    hip_check(hipGetLastError(), "int4_g128 FP32 reference down enqueue");
    if (b.combined) {
        const dim3 cb_grid((s.hidden + 255U) / 256U, s.rows);
        STRIX_HIP_LAUNCH(Wave32, int4_g128_fp32_ref_combine<<<cb_grid, 256, 0, stream>>>(
            b.rawdots, b.route_weights, b.combined, b.status, s.hidden, s.top_k));
        hip_check(hipGetLastError(), "int4_g128 FP32 reference combine enqueue");
    }
}
}
