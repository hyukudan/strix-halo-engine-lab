#pragma once

// deepseek41 routed experts in the EXL3 trellis form (FAST / TURBO, bit-changing): K2 (identity ds41-expert-k2-v1), K1
// and per-(expert, matrix) mixes of K2 and K1 (identity ds41-expert-k21-v1).
//
// Pack: a root directory with one directory per layer, L<l>/x.L<l>.c<chunk>.safetensors (or the chunk files directly in
// the root), holding per expert e and matrix w1 (gate), w3 (up), w2 (down) the EXL3 quadruple
// layers.<l>.ffn.experts.<e>.<w>.{trellis I16 [I/16][N/16][16 K], suh F16 [I], svh F16 [N], mul1 I32}. It is read with the
// deepseek41 trellis pack reader (ds41_trellis.hpp TrellisPack: geometry, mul1 marker, 128-aligned slices). Each
// (expert, matrix) carries its own K; a mixed pack (tools/ds41_k2k1_plan.py) stores some matrices as K2 and others as K1.
//
// Device form: the shared trellis MoE family (src/moe_core/exl3_trellis.hpp expert_split_rows on HIP,
// src/cuda/core/trellis_experts.cuh on CUDA). A layer whose matrices all have one K runs the uniform instantiation of
// that K (Bits = 1 or 2: the incumbent K2 kernels are unchanged); a mixed layer reads a per-(expert, matrix)
// descriptor {byte offset, K} and branches once per CTA, so a wave never mixes K. The tile bytes are used as stored.
// Two-rank expert TP splits the intermediate dimension like ds41-expert-tp2-i1152-v1: rank r holds gate/up output rows and
// down input columns [r * I / ranks, (r + 1) * I / ranks). The split policy is the single node one
// (moe_core::vector_splits of the whole expert), and a rank runs only the down splits inside its k range, so every
// gate/up output and every down split partial is the same as on one node; the down finish adds the partials of both
// ranks in ascending split order (split_plan below checks that the rank boundary is a split boundary).

#include "strix/lever.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strix::ds41 {
class TrellisPack;
}

namespace strix::ds41::k2 {

// Preserve the reference pass as the last allocation attempt. The caller
// bounds the request by both prompt capacity and the MoE window.
constexpr std::uint32_t smaller_pass(std::uint32_t rows) noexcept {
    if (rows > 1024U) return 1024U;
    return rows > 512U ? 512U : rows > 256U ? 256U : rows > 128U ? 128U : rows > 64U ? 64U : 0U;
}

inline constexpr const char* identity = "ds41-expert-k2-v1";
inline constexpr const char* identity_k1 = "ds41-expert-k1-v1";
inline constexpr const char* identity_mixed = "ds41-expert-k21-v1";

// Candidate FAST lever declaration. The standalone fixtures use the loader directly; the BatchForward / DevicePrefill
// binding (hip_ds41_k2_experts.hpp Experts) and the CUDA decode site read this switch with the pack below. Default off: a
// model default needs the full gate v2 verdict and timing.
inline constexpr lever::Decl decode_k2_experts_lever{
    .name = "decode_k2_experts", .env = "STRIX_DS41_K2_EXPERTS", .exactness = lever::Exactness::bit_changing,
    .default_on = false, .regime = {}, .conflicts = {},
    .source = "routed experts EXL3 K2 / K1 / K2+K1 pack (2.01 / 1.01 bpw per matrix, STRIX_DS41_K2_PACK): pilot dKL -0.0016 on 4 "
              "K2 layers; gate v2 on the 40-layer pack (FAST for K2, TURBO for K2+K1) and timing pending"};
inline constexpr const char* pack_env = "STRIX_DS41_K2_PACK";

// The K values a routed-expert matrix may carry (the device instantiations).
[[nodiscard]] constexpr bool admitted_bits(std::uint32_t bits) noexcept { return bits == 1U || bits == 2U; }

struct Geometry {
    std::uint32_t hidden = 5120;  // H: gate/up input, down output
    std::uint32_t inter = 2304;   // I: gate/up output, down input
    std::uint32_t experts = 384;
    // The K every matrix must carry (1 or 2; 3..8 for host fixtures of the loader only), or 0: each (expert, matrix) its own
    // K in {1, 2} (K1, K2 and mixed packs).
    std::uint32_t bits = 2;
};

enum class Mat : std::uint8_t { gate, up, down };  // pack w1, w3, w2
[[nodiscard]] const char* mat_suffix(Mat m) noexcept;
// layers.<layer>.ffn.experts.<expert>.<w1|w3|w2>
[[nodiscard]] std::string pack_name(std::uint32_t layer, std::uint32_t expert, Mat m);

// The intermediate range [first, first + count) a rank holds (128-aligned; throws otherwise).
struct RankSlice {
    std::uint32_t rank = 0, ranks = 1;
    std::uint32_t first = 0, count = 0;
};
[[nodiscard]] RankSlice rank_slice(const Geometry& g, std::uint32_t rank, std::uint32_t ranks);

// Split counts of the whole expert (shared policy moe_core::vector_splits) and the down splits a rank runs.
struct SplitPlan {
    std::uint32_t gate_splits = 0;   // over H, for gate and up
    std::uint32_t down_splits = 0;   // over I, for down
    std::uint32_t down_first = 0;    // the rank's down splits [down_first, down_end)
    std::uint32_t down_end = 0;
    std::uint32_t down_k_tile0 = 0;  // first k tile (of I / 16) the rank holds
};
// Throws if a split of the rank's range would cross the rank boundary (then the rank partials would not be single-node bits).
[[nodiscard]] SplitPlan split_plan(const Geometry& g, const RankSlice& s);

// Per-(expert, matrix) descriptor word of the device form: byte offset from the matrix region's base in the low 56 bits,
// K in the top 8 bits.
inline constexpr unsigned desc_bits_shift = 56U;
inline constexpr std::uint64_t desc_offset_mask = (std::uint64_t{1} << desc_bits_shift) - 1U;
[[nodiscard]] constexpr std::uint64_t make_desc(std::uint64_t offset, std::uint32_t bits) noexcept {
    return (offset & desc_offset_mask) | (std::uint64_t{bits} << desc_bits_shift);
}

// The parts of one layer's device image, in device order: three tile regions, then the suh and svh vectors.
enum class Part : std::uint8_t { gate, up, down, gate_suh, up_suh, down_suh, gate_svh, up_svh, down_svh };
inline constexpr std::size_t part_count = 9;

// Layout of one layer for one rank, from the pack's headers only (no tile bytes read). Matrix region m holds expert e's
// tiles at offset(e, m); suh / svh have fixed lengths per expert (H, H, slice.count / slice.count, slice.count, H).
struct LayerLayout {
    std::uint32_t layer = 0, expert_first = 0, expert_count = 0;
    Geometry geometry{};
    RankSlice slice{};
    std::vector<std::uint8_t> bits;      // [expert * 3 + matrix], expert local to expert_first
    std::vector<std::uint64_t> offsets;  // [expert * 3 + matrix], bytes from the matrix region's base
    std::array<std::uint64_t, part_count> part_bytes{};
    std::uint32_t uniform_bits = 0;      // K when every matrix has the same K, else 0
    [[nodiscard]] std::uint32_t matrix_bits(std::uint32_t local_expert, Mat m) const noexcept {
        return bits[std::size_t{local_expert} * 3U + static_cast<std::size_t>(m)];
    }
    [[nodiscard]] std::uint64_t matrix_offset(std::uint32_t local_expert, Mat m) const noexcept {
        return offsets[std::size_t{local_expert} * 3U + static_cast<std::size_t>(m)];
    }
    // Tile bytes of one (expert, matrix) of this rank: H x slice.count x K / 8.
    [[nodiscard]] std::uint64_t matrix_bytes(std::uint32_t local_expert, Mat m) const noexcept;
    // Bytes of every part before `p` in device order (where p starts in one allocation).
    [[nodiscard]] std::uint64_t part_offset(Part p) const noexcept;
    [[nodiscard]] std::uint64_t bytes() const noexcept;
    // Descriptor words [expert * 3 + matrix] (make_desc).
    [[nodiscard]] std::vector<std::uint64_t> descriptors() const;
    // Matrices of each K (index K, 0..2).
    [[nodiscard]] std::array<std::uint64_t, 3> matrices_by_bits() const noexcept;
};

// Host image of one layer's routed experts for one rank, in device order: per matrix, expert e's tile bytes at
// layout.matrix_offset(e, m), suh / svh F16 bits at e * length.
struct LayerImage {
    std::uint32_t layer = 0, expert_first = 0, expert_count = 0;
    Geometry geometry{};
    RankSlice slice{};
    LayerLayout layout{};
    std::uint64_t gate_tile_bytes = 0;  // per expert, gate and up (H x slice.count) of a uniform layer; 0 when mixed
    std::uint64_t down_tile_bytes = 0;  // per expert (slice.count x H) of a uniform layer; 0 when mixed
    std::vector<std::uint8_t> gate, up, down;
    std::vector<std::uint16_t> gate_suh, up_suh, down_suh;  // H, H, slice.count per expert
    std::vector<std::uint16_t> gate_svh, up_svh, down_svh;  // slice.count, slice.count, H per expert
    [[nodiscard]] std::uint64_t bytes() const noexcept;
};

// Bytes one rank holds per layer for `experts` experts of uniform K g.bits (trellis + suh + svh of the three matrices).
[[nodiscard]] std::uint64_t layer_bytes(const Geometry& g, const RankSlice& s, std::uint32_t experts);
// The same for one expert whose gate, up and down matrices carry K bits[0..2].
[[nodiscard]] std::uint64_t expert_bytes(const Geometry& g, const RankSlice& s, const std::array<std::uint32_t, 3>& bits);

// Receives one part chunk of a layer: `bytes` bytes for part `p` at byte offset `offset` from the part's start.
using PartSink = std::function<void(Part p, std::uint64_t offset, const std::uint8_t* data, std::uint64_t bytes)>;

// A pack root. Layer l reads <root>/L<l> when that directory exists, else <root> (one directory for all layers).
class Pack {
public:
    explicit Pack(std::filesystem::path root, Geometry g = {});
    ~Pack();
    Pack(const Pack&) = delete;
    Pack& operator=(const Pack&) = delete;
    [[nodiscard]] const std::filesystem::path& root() const noexcept { return root_; }
    [[nodiscard]] const Geometry& geometry() const noexcept { return geometry_; }
    // Experts [first, first + count) of `layer` for the rank; count 0 = to the last expert. Throws on a missing tensor,
    // a K other than geometry().bits (or outside {1, 2} when geometry().bits is 0), a geometry other than (H, I) or a
    // codebook other than mul1 (the marker is checked when the tensor is read).
    [[nodiscard]] LayerLayout plan_layer(std::uint32_t layer, const RankSlice& s, std::uint32_t first = 0, std::uint32_t count = 0);
    // Reads the layer one (expert, matrix) tensor at a time and hands every part chunk to `sink` (at most one tensor's
    // bytes in host memory; the reader drops each range from the page cache). Expert order, matrices gate, up, down.
    void stream_layer(const LayerLayout& layout, const PartSink& sink);
    // plan_layer + stream_layer into a host image (fixtures and host references).
    [[nodiscard]] LayerImage load_layer(std::uint32_t layer, const RankSlice& s, std::uint32_t first = 0, std::uint32_t count = 0);

private:
    TrellisPack& layer_pack(std::uint32_t layer);
    std::filesystem::path root_;
    Geometry geometry_;
    std::map<std::filesystem::path, std::unique_ptr<TrellisPack>> packs_;
};

// Announced identity of a configuration: the identity of the pack's K mix plus the TP form, e.g.
// "ds41-expert-k2-v1:tp2", "ds41-expert-k21-v1:single". uniform_bits 0 = mixed.
[[nodiscard]] std::string step_identity(std::uint32_t ranks, std::uint32_t uniform_bits = 2);
// Identity of an expert-parallel rank's routed step (whole experts per rank, the per-expert bits of one node), e.g.
// "ds41-expert-k21-v1:ep2".
[[nodiscard]] std::string ep_step_identity(std::uint32_t ranks, std::uint32_t uniform_bits = 2);

// Device bytes of the routed layers [first_layer, end_layer) of a pack on one node (the images plus their descriptor
// tables, as hip_ds41_k2_experts.hpp Experts allocates them), from the pack headers only; with an expert range, the bytes
// of an expert-parallel rank holding the whole experts [expert_first, expert_first + expert_count) (count 0: to the last).
[[nodiscard]] std::uint64_t planned_device_bytes(const std::filesystem::path& root, const Geometry& g, std::uint32_t first_layer,
                                                 std::uint32_t end_layer, std::uint32_t expert_first = 0,
                                                 std::uint32_t expert_count = 0);

// The pack's fingerprint: ds41_trellis.hpp trellis_dir_fingerprint over the root and every layer directory below it.
[[nodiscard]] std::string pack_fingerprint(const std::filesystem::path& root);
// When the pack root declares its checkpoint source revision (source_revision.txt or SOURCE_REVISION), it must match the
// base model's (general.source.revision of `gguf`, else the revision its file name names; ds41_checkpoint_revision.hpp
// pack_matches_base_revision); throws std::invalid_argument otherwise. A root without that file is not checked.
void require_source_revision(const std::filesystem::path& root, const std::filesystem::path& gguf);
// The routed banks of a slim target (deepseek41_model.hpp SlimRoutedBinder): plans every layer [0, layers) of the pack
// from its headers (throws on the first layer it cannot bind) and returns the receipt
// "k2:<step_identity(1, K)>:<pack_fingerprint>", K the one K of every matrix, else 0 (mixed).
[[nodiscard]] std::string slim_banks_receipt(const std::filesystem::path& root, const Geometry& g, std::uint32_t layers);

// STRIX_DS41_K2_EXPERTS (lever decode_k2_experts) with STRIX_DS41_K2_PACK: the pack root, or empty when the lever is off.
// Throws when the lever is on without an existing pack directory. Backend neutral: the HIP engines and the CUDA decode
// site resolve the same switch.
[[nodiscard]] std::filesystem::path pack_from_env();

}  // namespace strix::ds41::k2
