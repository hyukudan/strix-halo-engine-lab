#include "strix/moe_a8_down_contract.hpp"
#include "strix/moe/expert_union.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace strix::moe_q4k_a8 {
namespace {
void need(bool value,const char* why) { if(!value) throw std::invalid_argument(why); }
unsigned byte(std::byte x) { return std::to_integer<unsigned>(x); }
unsigned u16(std::span<const std::byte> b,std::size_t at) {return byte(b[at])|(byte(b[at+1])<<8U);}
float mul(float x,float y) {volatile float z=x*y;return z;}
float add(float x,float y) {volatile float z=x+y;return z;}
bool kquant(WeightOperand op) { return op == WeightOperand::q4_k || op == WeightOperand::q6_k; }
bool expanded_c1_down(WeightOperand op) { return kquant(op) || op == WeightOperand::int4_g128; }
// Q6_K group g (global g32 index) of one 210-byte block: J = s0 * sum_{i<16}(q_i-32)a_i + s1 * sum_{i>=16}(q_i-32)a_i
// (exact: |J| <= 16,646,144 < 2^24), c_g = delta * (d * float(J)). Element layout of ggml dequantize_row_q6_K.
float q6k_a8_group_term(std::span<const std::byte> b,const QuantizedRow& q,std::uint32_t g) {
    const unsigned j=g%8U,half=j/4U,quarter=j%4U;
    need(q.deltas[g]>0 && std::isfinite(q.deltas[g]),"A8 down oracle delta invalid");
    std::int64_t part[2]{},sum=0;
    for(unsigned i=0;i<32U;++i) {
        const auto c=q.codes[g*32U+i];need(c!=-128,"A8 down code -128 invalid");sum+=c;
        const unsigned low=(byte(b[half*64U+(quarter&1U)*32U+i])>>(quarter>=2U?4U:0U))&15U;
        const unsigned high=(byte(b[128U+half*32U+i])>>(2U*quarter))&3U;
        part[i/16U]+=static_cast<std::int64_t>(c)*(static_cast<int>(low|(high<<4U))-32);
    }
    need(sum==q.sums[g],"A8 down integer sum mismatch");
    const std::int64_t s0=std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(byte(b[192U+2U*j])));
    const std::int64_t s1=std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(byte(b[193U+2U*j])));
    const std::int64_t integer=s0*part[0]+s1*part[1];
    need(integer>=-16646144 && integer<=16646144,"Q6_K A8 down integer bound");
    const float d=half_bits_to_float(static_cast<std::uint16_t>(u16(b,208)));
    return mul(q.deltas[g],mul(d,static_cast<float>(integer)));
}
}
std::string_view down_numerical_identity(WeightOperand op) {
    if(op==WeightOperand::q4_k) return q4k_a8_down_numerical_identity;
    if(op==WeightOperand::q6_k) return q6k_a8_down_numerical_identity;
    if(op==WeightOperand::int4_g128) return int4_g128_a8_down_numerical_identity;
    need(op==WeightOperand::q5_1 || op==WeightOperand::q8_0 ||
         ((op==WeightOperand::q2_0 || op==WeightOperand::iq4_nl) && q20_a8_enabled()),
        "A8 down weights must be original Q5_1, Q8_0, Q4_K, Q6_K or int4_g128 (or Q2_0 / IQ4_NL with STRIX_GSQ_Q20_A8=1)");
    return op==WeightOperand::q5_1?q51_a8_down_numerical_identity:op==WeightOperand::q2_0?q20_a8_down_numerical_identity:
        op==WeightOperand::iq4_nl?iq4nl_a8_down_numerical_identity:q80_a8_down_numerical_identity;
}
std::string_view down_numerical_identity(std::uint32_t type) {
    return down_numerical_identity(operand_from_ggml_type(type));
}
std::uint64_t down_row_bytes(WeightOperand op,std::uint32_t intermediate) {
    if(op==WeightOperand::int4_g128) return weight::int4_g128::row_block_bytes(intermediate);
    if(kquant(op)) return static_cast<std::uint64_t>(intermediate/256U)*(op==WeightOperand::q4_k?144U:210U);
    if(op==WeightOperand::iq4_nl) return static_cast<std::uint64_t>(intermediate/32U)*18U;
    return op==WeightOperand::q2_0?static_cast<std::uint64_t>(intermediate/64U)*18U:
        static_cast<std::uint64_t>(intermediate/32U)*(op==WeightOperand::q5_1?24U:34U);
}
std::uint64_t down_row_bytes(std::uint32_t type,std::uint32_t intermediate) {
    return down_row_bytes(operand_from_ggml_type(type),intermediate);
}
void validate_down(const DownRequest& r,const DownBindings& b) {
    const WeightOperand down_op=resolved_down_operand(r);
    need(r.enabled && r.approved_numerical_identity==down_numerical_identity(down_op),
        "A8 down requires explicit matching numerical identity");
    const auto s=r.shape;
    need(r.swiglu_limit==moe::kSwigluNoClamp || (std::isfinite(r.swiglu_limit) && r.swiglu_limit>0.0F),
        "A8 down SwiGLU clamp limit must be +infinity (none) or finite positive");
    // Incumbent operand classes keep the Qwen bounds; K-quant and int4_g128 take the C1 envelope.
    const bool kq=kquant(down_op);
    const bool wide=expanded_c1_down(down_op);
    need(s.hidden>0 && s.hidden<=max_hidden && s.hidden%64U==0 && s.intermediate>0 &&
        s.intermediate<=(wide?c1_max_rows:max_rows) && s.intermediate%(kq?256U:128U)==0 &&
        s.experts>0 && s.experts<=max_experts && s.top_k>0 && s.top_k<=(wide?c1_max_top_k:max_top_k),
        "A8 down admits bounded H%64 I%128 E<=512 K<=10 (K-quant/int4_g128: I<=1536 K<=16, K-quant I%256) only");
    const std::uint64_t groups=static_cast<std::uint64_t>(s.top_k)*(s.intermediate/32U);
    const std::array<DeviceBytes,9> views{b.intermediates,b.weights,b.routes,b.codes,b.deltas,b.sums,b.rawdots,b.status,b.aggregate_status};
    const std::array<std::uint64_t,9> bytes{static_cast<std::uint64_t>(s.top_k)*2U*s.intermediate*4U,
        static_cast<std::uint64_t>(s.experts)*s.hidden*down_row_bytes(down_op,s.intermediate),
        static_cast<std::uint64_t>(s.top_k)*4U,static_cast<std::uint64_t>(s.top_k)*s.intermediate,
        groups*4U,groups*4U,static_cast<std::uint64_t>(s.top_k)*s.hidden*4U,4,4};
    // Q4_K down rows (144 B) use 16-byte vector loads; int4_g128 (68 B) uses 4-byte aligned loads; others need 2-byte alignment.
    const unsigned weight_align=down_op==WeightOperand::q4_k?16U:down_op==WeightOperand::int4_g128?4U:2U;
    const std::array<unsigned,9> align{16,weight_align,4,16,16,16,16,4,4};
    for(std::size_t i=0;i<views.size();++i) {
        if(i==8 && views[i].address==0 && views[i].bytes==0) continue;
        need(views[i].address!=0 && views[i].address%align[i]==0 && views[i].bytes==bytes[i] &&
            bytes[i]<=std::numeric_limits<std::uintptr_t>::max()-views[i].address,
            "A8 down view alignment/address/exact extent invalid");
        for(std::size_t j=0;j<i;++j)
            need(views[i].address+views[i].bytes<=views[j].address ||
                views[j].address+views[j].bytes<=views[i].address,"A8 down views must be disjoint");
    }
}
void validate_down_union(const DownRequest& r,const DownBindings& b,std::uint32_t rows,DeviceBytes plan,
                         UnionPlanLayout layout) {
    namespace eu=strix::moe::expert_union;
    const WeightOperand down_op=resolved_down_operand(r);
    const auto bytes = layout == UnionPlanLayout::compact
        ? compact_union_plan_bytes(rows, r.shape.top_k, r.shape.experts)
        : eu::admits(rows, r.shape.top_k) ? eu::plan_bytes : 0U;
    need(bytes != 0U && expanded_c1_down(down_op),
        "A8 down union rows admit a bounded plan and the K-quant / int4_g128 class (Q4_K / Q6_K / int4_g128) only");
    const std::uint64_t n=rows;
    const std::array<DeviceBytes,6> per_row{b.intermediates,b.routes,b.codes,b.deltas,b.sums,b.rawdots};
    const std::array<unsigned, 6> alignments{16U, 4U, 16U, 16U, 16U, 16U};
    for (std::size_t i = 0; i < per_row.size(); ++i) {
        const auto v = per_row[i];
        need(v.bytes % n == 0U && v.bytes <= std::numeric_limits<std::uintptr_t>::max() - v.address &&
             (n == 1U || v.bytes / n % alignments[i] == 0U), "A8 down union per-row view extents or alignment invalid");
    }
    DownBindings row = b;
    for (auto* view : {&row.intermediates, &row.routes, &row.codes, &row.deltas, &row.sums, &row.rawdots})
        view->bytes /= n;
    validate_down(r, row);
    need(plan.address!=0 && plan.address%16U==0 && plan.bytes==bytes &&
        plan.bytes<=std::numeric_limits<std::uintptr_t>::max()-plan.address,"A8 down union plan view invalid");
    // Whole extents pairwise disjoint (validate_down's rule), the plan included.
    const std::array<DeviceBytes,10> views{b.intermediates,b.weights,b.routes,b.codes,b.deltas,b.sums,b.rawdots,b.status,
        b.aggregate_status,plan};
    for(std::size_t i=0;i<views.size();++i) {
        if(i==8 && views[i].address==0 && views[i].bytes==0) continue;
        for(std::size_t j=0;j<i;++j) {
            if(j==8 && views[j].address==0 && views[j].bytes==0) continue;
            need(views[i].address+views[i].bytes<=views[j].address ||
                views[j].address+views[j].bytes<=views[i].address,"A8 down union views and the plan must be disjoint");
        }
    }
}
std::array<std::uint8_t,32> decode_down_q51_codes(std::span<const std::byte> b) {
    need(b.size()==24,"Q5_1 block requires24bytes");std::array<std::uint8_t,32> result{};
    for(unsigned i=0;i<32;++i) {
        const auto q=byte(b[8U+i%16U]);
        const auto low=(i<16?q:q>>4U)&15U;
        const auto high=(byte(b[4U+i/8U])>>(i%8U))&1U;
        result[i]=static_cast<std::uint8_t>(low|(high<<4U));
    }
    return result;
}
QuantizedRow quantize_down_values(std::span<const float> x) {
    require_f32_environment();need(!x.empty() && x.size()<=c1_max_rows && x.size()%128U==0,"A8 down row length invalid");
    QuantizedRow q;q.codes.resize(x.size());q.deltas.resize(x.size()/32U);q.sums.resize(x.size()/32U);
    for(std::size_t g=0;g<q.deltas.size();++g) {
        float a=0;for(unsigned j=0;j<32;++j) {need(std::isfinite(x[g*32U+j]),"A8 down rejects nonfinite h");a=std::max(a,std::fabs(x[g*32U+j]));}
        const bool tiny=a>0 && a<0x1p-119F;
        volatile float divided=a/127.0F;
        const float d=a==0 || tiny?1.0F:divided;
        need(d>0 && std::isfinite(d),"A8 down delta invalid");q.deltas[g]=d;
        for(unsigned j=0;j<32;++j) {
            volatile float ratio=tiny?0.0F:x[g*32U+j]/d;
            const auto c=static_cast<std::int8_t>(std::clamp(std::nearbyint(static_cast<float>(ratio)),-127.0F,127.0F));
            q.codes[g*32U+j]=c;q.sums[g]+=c;
        }
    }
    return q;
}
float evaluate_down_row(std::span<const std::byte> w,const QuantizedRow& q,WeightOperand op) {
    require_f32_environment();static_cast<void>(down_numerical_identity(op));
    need(!q.codes.empty() && q.codes.size()<=(expanded_c1_down(op)?c1_max_rows:max_rows) && q.codes.size()%128U==0 &&
        q.deltas.size()==q.codes.size()/32U && q.sums.size()==q.deltas.size(),"A8 down oracle image shape invalid");
    need(w.size()==down_row_bytes(op,static_cast<std::uint32_t>(q.codes.size())),"A8 down packed row size invalid");
    if(op==WeightOperand::int4_g128) return evaluate_int4_g128_row(w,q);
    if(op==WeightOperand::q4_k) return evaluate_row(w,q);  // the gate/up Q4K A8 oracle: same term, lanes and tree
    if(op==WeightOperand::q6_k) {
        need(q.codes.size()%256U==0,"Q6_K A8 down row length invalid");
        std::array<float,4> accum{};
        for(std::size_t block=0;block<q.codes.size()/256U;++block) for(unsigned pair=0;pair<4U;++pair) {
            float c[2]{};
            for(unsigned k=0;k<2U;++k) c[k]=q6k_a8_group_term(w.subspan(block*210U,210U),q,
                static_cast<std::uint32_t>(block*8U+pair*2U+k));
            const float paired=add(c[0],c[1]);accum[pair]=add(accum[pair],paired);
        }
        const float value=add(add(accum[0],accum[1]),add(accum[2],accum[3]));
        need(std::isfinite(value),"Q6_K A8 down combine overflow/nonfinite");
        return value;
    }
    if(op==WeightOperand::iq4_nl) {
        std::array<float,4> lanes{};
        for(std::size_t g=0;g<q.deltas.size();++g) {
            const auto group=gsq_iq_group(20,w,static_cast<std::uint32_t>(g));
            std::int64_t sum=0,integer=0;
            for(unsigned j=0;j<32;++j){const auto c=q.codes[g*32U+j];need(c!=-128,"A8 down code -128 invalid");sum+=c;
                integer+=static_cast<std::int64_t>(c)*group.v[j];}
            need(sum==q.sums[g],"A8 down integer sum mismatch");
            const float contribution=mul(q.deltas[g],mul(group.s0,static_cast<float>(integer)));
            lanes[g%4U]=add(lanes[g%4U],contribution);
        }
        return add(add(lanes[0],lanes[1]),add(lanes[2],lanes[3]));
    }
    if(op==WeightOperand::q2_0) {
        std::array<float,4> lanes{};
        for(std::size_t g=0;g<q.deltas.size();++g) {
            need(q.deltas[g]>0 && std::isfinite(q.deltas[g]),"A8 down oracle delta invalid");
            const auto b=w.subspan((g/2U)*18U,18U);
            std::int64_t sum=0,integer=0;
            for(unsigned j=0;j<32;++j) {
                const auto c=q.codes[g*32U+j];need(c!=-128,"A8 down code -128 invalid");sum+=c;
                const auto e=(g%2U)*32U+j;
                integer+=static_cast<std::int64_t>(c)*static_cast<int>((byte(b[2U+e/4U])>>(2U*(e%4U)))&3U);
            }
            need(sum==q.sums[g] && std::abs(integer-sum)<=16256,"A8 down integer sum/bound mismatch");
            const float d=half_bits_to_float(static_cast<std::uint16_t>(u16(b,0)));
            const float contribution=mul(q.deltas[g],mul(d,static_cast<float>(integer-sum)));
            lanes[g%4U]=add(lanes[g%4U],contribution);
        }
        return add(add(lanes[0],lanes[1]),add(lanes[2],lanes[3]));
    }
    const bool is_q51=op==WeightOperand::q5_1;
    const auto block_bytes=is_q51?24U:34U;
    std::array<float,4> lanes{};
    for(std::size_t g=0;g<q.deltas.size();++g) {
        need(q.deltas[g]>0 && std::isfinite(q.deltas[g]),"A8 down oracle delta invalid");
        const auto b=w.subspan(g*block_bytes,block_bytes);
        const auto codes=is_q51?decode_down_q51_codes(b):std::array<std::uint8_t,32>{};
        std::int64_t sum=0,integer=0;
        for(unsigned j=0;j<32;++j) {
            const auto c=q.codes[g*32U+j];need(c!=-128,"A8 down code -128 invalid");sum+=c;
            const int weight=is_q51?static_cast<int>(codes[j]):static_cast<int>(std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(byte(b[2U+j]))));
            integer+=static_cast<std::int64_t>(c)*weight;
        }
        need(sum==q.sums[g] && std::abs(integer)<=(is_q51?125984:520192),"A8 down integer sum/bound mismatch");
        const float d=half_bits_to_float(static_cast<std::uint16_t>(u16(b,0)));
        float contribution=mul(d,static_cast<float>(integer));
        if(is_q51) contribution=add(contribution,mul(half_bits_to_float(static_cast<std::uint16_t>(u16(b,2))),static_cast<float>(sum)));
        contribution=mul(q.deltas[g],contribution);
        lanes[g%4U]=add(lanes[g%4U],contribution);
    }
    return add(add(lanes[0],lanes[1]),add(lanes[2],lanes[3]));
}
float evaluate_down_row(std::span<const std::byte> w,const QuantizedRow& q,std::uint32_t type) {
    return evaluate_down_row(w,q,operand_from_ggml_type(type));
}
} // namespace strix::moe_q4k_a8
