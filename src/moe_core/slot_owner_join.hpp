#pragma once
// Routed slots of a split-weight tensor-parallel MoE pass (two ranks, experts resident by id: strix/pair/expert_residency.hpp).
// Every rank routes every row (replicated router), so every rank holds the same ids [rows][top_k]. A rank runs the expert
// launches over ALL slots with LocalIds: the slots of an expert it keeps run that expert, the others run the stand-in id
// `standin` (a readable zero matrix of the same row image the caller puts at table[standin]); the slot kernels are the
// incumbent bodies (no owner test inside them, so their machine code does not change). After the gather of the slot rows
// (slot[rank] = this rank's rows, slot[1 - rank] = the peer's, the shared pair gather), OwnerJoin keeps for every slot the
// row of the rank that keeps its expert. Each kept row has the bits of the one-rank launch (per-slot rows are independent of
// the other slots), and the combine then reads the slots in the one-rank order: the joined pass is bitwise the one-rank pass.
// Home: shared (HIP MoE core). Bound by: ERNIE pair tensor-parallel decode (src/ernie/hip/ffn_device.hpp).
#include "core/row_transforms.hpp"
#include "xport/int8_g256_wire_hip.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strix::moe_core::slot_owner {

// Ids a rank launches: its kept experts [first, end) as routed, every other slot the stand-in id.
struct LocalIds {
    const std::uint32_t* ids;
    std::uint32_t* local;
    std::uint32_t first, end, standin;
    __device__ void operator()(std::size_t i) const {
        const std::uint32_t id = ids[i];
        local[i] = id >= first && id < end ? id : standin;
    }
};

// out[slot][c] = (expert of slot kept by `rank`) ? mine[slot][c] : peer[slot][c]  (width floats per slot row).
template <class Word>
struct JoinValues {
    const std::uint32_t* ids;
    const Word* mine;
    const Word* peer;
    float* out;
    std::uint32_t first, end;  // this rank's kept ids
    unsigned width;
    __device__ void operator()(std::size_t i) const {
        const std::uint32_t id = ids[i / width];
        const Word value = id >= first && id < end ? mine[i] : peer[i];
        if constexpr (std::is_same_v<Word, std::uint16_t>) out[i] = __uint_as_float(unsigned{value} << 16U);
        else out[i] = value;
    }
};

struct OwnerJoin : JoinValues<float> {};

inline hipError_t local_ids(const std::uint32_t* ids, std::uint32_t* local, unsigned slots, std::uint32_t first,
                            std::uint32_t end, std::uint32_t standin, hipStream_t stream) {
    return core::row_transforms::elements(std::size_t{slots}, LocalIds{ids, local, first, end, standin}, stream);
}

inline hipError_t join(const std::uint32_t* ids, const float* mine, const float* peer, float* out, unsigned slots,
                       unsigned width, std::uint32_t first, std::uint32_t end, hipStream_t stream) {
    return core::row_transforms::elements(std::size_t{slots} * width, OwnerJoin{{ids, mine, peer, out, first, end, width}},
                                          stream);
}

// Read exact BF16 wire halves. Select the owner before widening.
inline hipError_t join(const std::uint32_t* ids, const std::uint16_t* mine, const std::uint16_t* peer, float* out,
                       unsigned slots, unsigned width, std::uint32_t first, std::uint32_t end, hipStream_t stream) {
    const JoinValues<std::uint16_t> rows{ids, mine, peer, out, first, end, width};
    return core::row_transforms::elements(std::size_t{slots} * width, rows, stream);
}

// Read INT8_G256 packed wire halves. Select the owner before dequantizing.
struct JoinInt8G256Values {
    const std::uint32_t* ids;
    const std::uint32_t* mine;
    const std::uint32_t* peer;
    std::size_t groups;
    float* out;
    std::uint32_t first, end;
    unsigned width;
    __device__ void operator()(std::size_t i) const {
        const std::uint32_t id = ids[i / width];
        const std::uint32_t* src = id >= first && id < end ? mine : peer;
        out[i] = xport::int8_g256_wire::decode_at(src, groups, i);
    }
};

inline hipError_t join_int8_g256(const std::uint32_t* ids, const std::uint32_t* mine, const std::uint32_t* peer,
                                 std::size_t groups, float* out, unsigned slots, unsigned width, std::uint32_t first,
                                 std::uint32_t end, hipStream_t stream) {
    const JoinInt8G256Values rows{ids, mine, peer, groups, out, first, end, width};
    return core::row_transforms::elements(std::size_t{slots} * width, rows, stream);
}

}  // namespace strix::moe_core::slot_owner
