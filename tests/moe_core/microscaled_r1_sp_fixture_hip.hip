// Device bit fixture of the Strix pack (SP3 / SP2) expert launches (moe_core/microscaled_r1_sp_launch.hpp) on
// Inkling-shaped experts (hidden 2304, ffn 1152, top-8): random SP matrices are encoded and published as blobs (16-byte
// header + payload, the layout of the pack image), launch_gate_up_sp + launch_down_combine_sp run on 8 routed rows, and
// activations and outputs are compared bit for bit with a plain reference kernel that reads the host decoder's
// dequantised FP32 weights (the encoder's output, equal bit for bit to weight::sp::decode) in the family's lane order
// (lane l owns 32-column chunks l, l + 32, ..., ascending FMA, butterfly) with the same epilogues. Both banks of the
// fixture are one "layer": SP3 gate_up with SP3 down (reported as `sp3`), and SP3 gate_up with SP2 down (`sp3+sp2`).
// Exit 0 only when every output matches. Not a ctest (needs a GPU).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "moe_core/microscaled_r1_sp_launch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace r1 = strix::moe_core::microscaled_r1;
namespace sp = strix::weight::sp;
namespace packed = strix::weight::microscaled;
using Expert = strix::moe_core::device_grouped::ExpertWeights;

constexpr unsigned kExperts = 10U, kTopK = 8U, kHidden = 2304U, kFfn = 1152U, kRows = 8U;
constexpr float kGateCap = 7.0F, kUpCap = 7.0F;

#define CHECK_HIP(x)                                                                              \
    do {                                                                                          \
        if (const hipError_t e = (x); e != hipSuccess) {                                          \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e)); \
            std::exit(2);                                                                         \
        }                                                                                         \
    } while (0)

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    CHECK_HIP(hipMalloc(&device, host.size() * sizeof(T)));
    CHECK_HIP(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
    return device;
}

// Lane-ordered dot of one FP32 weight row with BF16-rounded inputs (the family's stream order and butterfly).
template <class Input>
__device__ float ref_dot(const float* row, const Input* input, unsigned width, unsigned lane) {
    float acc = 0.0F;
    for (unsigned chunk = lane; chunk < width / 32U; chunk += 32U) {
        for (unsigned j = 0; j < 32U; ++j) acc = __fmaf_rn(row[chunk * 32U + j], r1::detail::input_bf16(input[chunk * 32U + j]), acc);
    }
    return r1::detail::gemv::butterfly_sum(acc);
}

// grid (ffn, rows * top_k), one wave per output column.
__global__ void ref_gate_up(const float* const* gate_up, const unsigned* ids, const float* input, std::uint16_t* activation) {
    const unsigned col = blockIdx.x, assignment = blockIdx.y, lane = threadIdx.x;
    const float* w = gate_up[ids[assignment]];
    const float* x = input + std::size_t{assignment / kTopK} * kHidden;
    const float gate = ref_dot(w + std::size_t{col} * kHidden, x, kHidden, lane);
    const float up = ref_dot(w + std::size_t{kFfn + col} * kHidden, x, kHidden, lane);
    if (lane == 0U) {
        const strix::moe::SoftcappedSwiglu<r1::detail::activation::DeviceMath> swiglu{kGateCap, kUpCap};
        activation[std::size_t{assignment} * kFfn + col] = r1::detail::activation::activate_bf16(swiglu, gate, up);
    }
}

// grid (hidden, rows), one wave per output column.
__global__ void ref_down(const float* const* down, const unsigned* ids, const float* weights, const std::uint16_t* activation,
                         float* output) {
    const unsigned col = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    __shared__ float terms[kTopK];
    for (unsigned slot = 0; slot < kTopK; ++slot) {
        const unsigned expert = ids[row * kTopK + slot];
        const float projected = ref_dot(down[expert] + std::size_t{col} * kFfn,
                                        activation + (std::size_t{row} * kTopK + slot) * kFfn, kFfn, lane);
        if (lane == 0U) {
            unsigned rank = 0;
            for (unsigned i = 0; i < kTopK; ++i) {
                const unsigned other = ids[row * kTopK + i];
                rank += other < expert || (other == expert && i < slot);
            }
            terms[rank] = r1::detail::combine::weighted_bf16<false>(weights[row * kTopK + slot], projected);
        }
    }
    if (lane == 0U) {
        float sum = 0.0F;
        for (unsigned slot = 0; slot < kTopK; ++slot) sum = __fadd_rn(sum, terms[slot]);
        output[std::size_t{row} * kHidden + col] = r1::detail::combine::rounded_bf16<false>(sum);
    }
}

struct Matrices {
    std::vector<std::uint8_t> blobs;  // header + payload per matrix, 16-byte aligned
    std::vector<std::size_t> offsets;
    std::vector<float> dequant;  // rows * columns per matrix
};

template <unsigned Bits>
void encode_bank(std::mt19937& rng, unsigned count, std::size_t rows, std::size_t columns, Matrices& out) {
    using S = sp::Storage<Bits>;
    std::normal_distribution<float> normal(0.0F, 0.05F);
    std::vector<float> w(rows * columns);
    std::vector<std::uint8_t> payload(rows * S::row_bytes(columns));
    for (unsigned e = 0; e < count; ++e) {
        for (auto& x : w) x = normal(rng);
        const auto header = sp::make_header<S>(w.data(), rows, columns, sp::default_table<Bits>());
        const std::size_t dq_at = out.dequant.size();
        out.dequant.resize(dq_at + rows * columns);
        sp::encode_rows<S>(w.data(), rows, columns, header, payload.data(), out.dequant.data() + dq_at);
        out.offsets.push_back(out.blobs.size());
        out.blobs.resize(out.blobs.size() + sp::kHeaderBytes + payload.size());
        header.write(out.blobs.data() + out.offsets.back());
        std::memcpy(out.blobs.data() + out.offsets.back() + sp::kHeaderBytes, payload.data(), payload.size());
        out.blobs.resize((out.blobs.size() + 15U) / 16U * 16U);
    }
}

// Runs one bank (gate_up SP3, down SP`down_bits`); returns the number of mismatching words (activations + outputs).
unsigned run_bank(unsigned down_bits, const char* label, std::mt19937& rng) {
    Matrices up, dn;
    encode_bank<3>(rng, kExperts, 2U * kFfn, kHidden, up);
    if (down_bits == 3U) encode_bank<3>(rng, kExperts, kHidden, kFfn, dn);
    else encode_bank<2>(rng, kExperts, kHidden, kFfn, dn);
    std::uint8_t* d_up = upload(up.blobs);
    std::uint8_t* d_dn = upload(dn.blobs);
    float* d_up_dq = upload(up.dequant);
    float* d_dn_dq = upload(dn.dequant);
    std::vector<Expert> experts(kExperts);
    std::vector<const float*> gate_up_dq(kExperts), down_dq(kExperts);
    for (unsigned e = 0; e < kExperts; ++e) {
        experts[e].gate_up = {d_up + up.offsets[e], nullptr, 2U * kFfn, kHidden};
        experts[e].down = {d_dn + dn.offsets[e], nullptr, kHidden, kFfn};
        gate_up_dq[e] = d_up_dq + std::size_t{e} * 2U * kFfn * kHidden;
        down_dq[e] = d_dn_dq + std::size_t{e} * kHidden * kFfn;
    }
    std::vector<unsigned> ids(kRows * kTopK);
    std::vector<float> weights(kRows * kTopK), input(kRows * kHidden);
    std::uniform_real_distribution<float> uni(0.05F, 0.3F);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (unsigned r = 0; r < kRows; ++r) {
        std::vector<unsigned> pool(kExperts);
        for (unsigned e = 0; e < kExperts; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (unsigned s = 0; s < kTopK; ++s) {
            ids[r * kTopK + s] = pool[s];
            weights[r * kTopK + s] = uni(rng);
        }
        for (unsigned k = 0; k < kHidden; ++k) input[r * kHidden + k] = normal(rng);
    }
    Expert* d_experts = upload(experts);
    const float** d_gate_up_dq = reinterpret_cast<const float**>(upload(gate_up_dq));
    const float** d_down_dq = reinterpret_cast<const float**>(upload(down_dq));
    unsigned* d_ids = upload(ids);
    float* d_weights = upload(weights);
    float* d_input = upload(input);
    std::uint16_t *d_act = nullptr, *d_act_ref = nullptr;
    float *d_out = nullptr, *d_out_ref = nullptr;
    CHECK_HIP(hipMalloc(&d_act, std::size_t{kRows} * kTopK * kFfn * 2U));
    CHECK_HIP(hipMalloc(&d_act_ref, std::size_t{kRows} * kTopK * kFfn * 2U));
    CHECK_HIP(hipMalloc(&d_out, std::size_t{kRows} * kHidden * 4U));
    CHECK_HIP(hipMalloc(&d_out_ref, std::size_t{kRows} * kHidden * 4U));
    r1::Args args{d_experts, d_ids, d_weights, nullptr, d_input, d_act, d_out, kExperts, kHidden, kFfn, kGateCap, kUpCap};
    CHECK_HIP(r1::launch_gate_up_sp<kTopK>(3U, args, nullptr, kRows));
    CHECK_HIP(r1::launch_down_combine_sp<kTopK>(down_bits, args, nullptr, kRows));
    ref_gate_up<<<dim3(kFfn, kRows * kTopK), 32>>>(d_gate_up_dq, d_ids, d_input, d_act_ref);
    ref_down<<<dim3(kHidden, kRows), 32>>>(d_down_dq, d_ids, d_weights, d_act_ref, d_out_ref);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<std::uint16_t> act(kRows * kTopK * kFfn), act_ref(act.size());
    std::vector<float> out(kRows * kHidden), out_ref(out.size());
    CHECK_HIP(hipMemcpy(act.data(), d_act, act.size() * 2U, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(act_ref.data(), d_act_ref, act.size() * 2U, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(out.data(), d_out, out.size() * 4U, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(out_ref.data(), d_out_ref, out.size() * 4U, hipMemcpyDeviceToHost));
    unsigned bad_act = 0, bad_out = 0;
    for (std::size_t i = 0; i < act.size(); ++i) bad_act += act[i] != act_ref[i];
    for (std::size_t i = 0; i < out.size(); ++i) bad_out += std::memcmp(&out[i], &out_ref[i], 4U) != 0;
    std::printf("%s: activation mismatches %u of %zu, output mismatches %u of %zu\n", label, bad_act, act.size(), bad_out,
                out.size());
    for (void* p : {static_cast<void*>(d_up), static_cast<void*>(d_dn), static_cast<void*>(d_up_dq), static_cast<void*>(d_dn_dq),
                    static_cast<void*>(d_experts), static_cast<void*>(d_gate_up_dq), static_cast<void*>(d_down_dq),
                    static_cast<void*>(d_ids), static_cast<void*>(d_weights), static_cast<void*>(d_input),
                    static_cast<void*>(d_act), static_cast<void*>(d_act_ref), static_cast<void*>(d_out),
                    static_cast<void*>(d_out_ref)})
        CHECK_HIP(hipFree(p));
    return bad_act + bad_out;
}

// Decode-regime timing of the SP launches: one routed row, top-8, each call on its own set of 8 experts (copies of one
// encoded bank at distinct addresses; the sets together exceed the last-level cache, so a set is cold when it returns).
// Prints microseconds per launch and the weight bytes it streams per microsecond.
void time_bank(unsigned down_bits, const char* label, std::mt19937& rng) {
    constexpr unsigned kSets = 8U, kCalls = 400U, kWarm = 16U;
    Matrices up, dn;
    encode_bank<3>(rng, kTopK, 2U * kFfn, kHidden, up);
    if (down_bits == 3U) encode_bank<3>(rng, kTopK, kHidden, kFfn, dn);
    else encode_bank<2>(rng, kTopK, kHidden, kFfn, dn);
    std::vector<std::uint8_t> up_all(up.blobs.size() * kSets), dn_all(dn.blobs.size() * kSets);
    for (unsigned s = 0; s < kSets; ++s) {
        std::memcpy(up_all.data() + s * up.blobs.size(), up.blobs.data(), up.blobs.size());
        std::memcpy(dn_all.data() + s * dn.blobs.size(), dn.blobs.data(), dn.blobs.size());
    }
    std::uint8_t* d_up = upload(up_all);
    std::uint8_t* d_dn = upload(dn_all);
    std::vector<Expert> experts(kSets * kTopK);
    std::vector<unsigned> ids(kSets * kTopK);
    for (unsigned s = 0; s < kSets; ++s) {
        for (unsigned e = 0; e < kTopK; ++e) {
            experts[s * kTopK + e].gate_up = {d_up + s * up.blobs.size() + up.offsets[e], nullptr, 2U * kFfn, kHidden};
            experts[s * kTopK + e].down = {d_dn + s * dn.blobs.size() + dn.offsets[e], nullptr, kHidden, kFfn};
            ids[s * kTopK + e] = s * kTopK + e;
        }
    }
    std::vector<float> weights(kTopK, 0.125F), input(kHidden);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (auto& x : input) x = normal(rng);
    Expert* d_experts = upload(experts);
    unsigned* d_ids = upload(ids);
    float* d_weights = upload(weights);
    float* d_input = upload(input);
    std::uint16_t* d_act = nullptr;
    float* d_out = nullptr;
    CHECK_HIP(hipMalloc(&d_act, std::size_t{kTopK} * kFfn * 2U));
    CHECK_HIP(hipMalloc(&d_out, std::size_t{kHidden} * 4U));
    r1::Args args{d_experts, d_ids, d_weights, nullptr, d_input, d_act, d_out, kSets * kTopK, kHidden, kFfn, kGateCap, kUpCap};
    hipEvent_t start, stop;
    CHECK_HIP(hipEventCreate(&start));
    CHECK_HIP(hipEventCreate(&stop));
    const auto time = [&](bool gate_up) {
        float ms = 0.0F;
        for (unsigned c = 0; c < kWarm + kCalls; ++c) {
            if (c == kWarm) CHECK_HIP(hipEventRecord(start, nullptr));
            args.ids = d_ids + (c % kSets) * kTopK;
            if (gate_up) CHECK_HIP(r1::launch_gate_up_sp<kTopK>(3U, args, nullptr, 1U));
            else CHECK_HIP(r1::launch_down_combine_sp<kTopK>(down_bits, args, nullptr, 1U));
        }
        CHECK_HIP(hipEventRecord(stop, nullptr));
        CHECK_HIP(hipEventSynchronize(stop));
        CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
        return 1000.0 * ms / kCalls;
    };
    const double up_us = time(true), dn_us = time(false);
    const double up_bytes = static_cast<double>(up.blobs.size()), dn_bytes = static_cast<double>(dn.blobs.size());
    std::printf("%s timing rows=1 experts=8: gate_up us %.2f MBps %.0f down us %.2f MBps %.0f\n", label, up_us,
                up_bytes / up_us, dn_us, dn_bytes / dn_us);
    CHECK_HIP(hipEventDestroy(start));
    CHECK_HIP(hipEventDestroy(stop));
    for (void* p : {static_cast<void*>(d_up), static_cast<void*>(d_dn), static_cast<void*>(d_experts),
                    static_cast<void*>(d_ids), static_cast<void*>(d_weights), static_cast<void*>(d_input),
                    static_cast<void*>(d_act), static_cast<void*>(d_out)})
        CHECK_HIP(hipFree(p));
}

}  // namespace

int main(int argc, char** argv) {
    std::mt19937 rng(20261128U);
    const unsigned sp3 = run_bank(3U, "sp3 bank", rng);
    std::printf("sp3 expert fixture: rows=%u layers=1 mismatches=%u\n", kRows, sp3);
    const unsigned mixed = run_bank(2U, "sp3+sp2 bank", rng);
    std::printf("sp3+sp2 expert fixture: rows=%u layers=1 mismatches=%u\n", kRows, mixed);
    if (argc > 1 && std::strcmp(argv[1], "--time") == 0) {
        time_bank(3U, "sp3", rng);
        time_bank(2U, "sp3+sp2", rng);
    }
    return sp3 + mixed == 0U ? 0 : 1;
}
