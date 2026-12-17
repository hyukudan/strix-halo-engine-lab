#pragma once
// deepseek41 CUDA routed experts from an EXL3 trellis K2 / K1 / mixed K2+K1 pack (ds41::k2::Pack, the same pack and
// codec as the HIP path; FAST lever decode_k2_experts, default OFF). The layers' images live on the device; every
// routed-expert site of the CUDA object (CudaPrefillOptions::routed_site: run() chunks and step() sites) runs
// - the engine's routes (enqueue_moe_routes), split in passes of at most pass_rows rows;
// - the shared CUDA trellis experts (src/cuda/core/trellis_experts.hpp) into the raw slot vectors;
// - the shared expert (site.shared_expert, or the wait for site.shared_join);
// - the engine's combine (enqueue_moe_combine: (shared + low) + high, ascending expert id, with the site's hc fields).
// The object then reads no GGUF routed-expert bytes (bind() sets every tier to file, no slots, no streamer).
#include "strix/cuda/ds41_prefill.hpp"
#include "strix/ds41_k2_experts.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace strix::ds41::cuda {

class K2Experts {
public:
    struct Options {
        std::filesystem::path pack;
        std::uint32_t first_layer = 0, end_layer = 40;
        k2::Geometry geometry{5120, 2304, 384, 0};  // bits 0: per-matrix K in {1, 2}
        std::uint32_t top_k = 6;
        float limit = 10.0F;          // swiglu limit
        std::uint32_t capacity_rows = 8;  // most rows of one site (routes and combine)
        std::uint32_t pass_rows = 8;      // rows per expert pass (the trellis workspace)
        bool verbose = true;
        bool mma = false;  // draft unsplit FP16 Tensor Core arithmetic
    };
    K2Experts();
    ~K2Experts();
    K2Experts(const K2Experts&) = delete;
    K2Experts& operator=(const K2Experts&) = delete;

    void load(const Options& o);
    [[nodiscard]] bool active() const noexcept;
    // Routes, trellis experts, shared expert and combine of one site (stream-ordered on site.stream; capturable).
    void enqueue(const CudaMoeSite& site) const;
    // Makes `o` call this object for every routed-expert site and read no routed-expert weights of its own.
    void bind(CudaPrefillOptions& o) const;
    [[nodiscard]] std::size_t device_bytes() const noexcept;     // layer images and descriptor tables
    [[nodiscard]] std::size_t workspace_bytes() const noexcept;  // routes, passes and trellis scratch
    [[nodiscard]] std::string identity() const;                  // ds41 step identity + the CUDA arithmetic identity
    [[nodiscard]] std::string describe() const;                  // one line of JSON

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

// The pack of a CUDA DS41 app: the --k2-experts value when given, else STRIX_DS41_K2_EXPERTS / STRIX_DS41_K2_PACK
// (k2::pack_from_env); empty = off. A pack root that declares its source revision must match the model `gguf`'s
// (k2::require_source_revision).
[[nodiscard]] std::filesystem::path k2_pack_from(const std::string& cli, const std::filesystem::path& gguf);

}  // namespace strix::ds41::cuda
