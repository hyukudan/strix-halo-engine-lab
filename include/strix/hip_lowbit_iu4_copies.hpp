#pragma once
// Calibrated IU4 g64 copies of Q8_0 dense projections, shared by every engine that registers q8_rows IU4 copies
// (q6p::iu4, hip_q8_rows_iu4.hpp): a calibrated low-bit pack (strix-lowbit-calib-pack, strix.q4_g64 matrices;
// docs/engine/lowbit-calibration.md) bound to the raw SHA-256 of the model file the engine loads (the cached content
// hash), plus that file's checkpoint index, so each packed matrix's source digest is checked against the Q8_0 bytes in
// the file. A held matrix is relaid into the IU4 copy layout (core::onfly::q4_g64_to_copy: no requantisation).
// device_copy_backing: the lease of a device copy, whose final release fences the device before hipFree.
// Home: shared (host side of the HIP IU4 copies); engines name the tensors, never re-implement the binding.
#include "strix/weight/lowbit_pack.hpp"
#include "strix/weight/pack_source.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix::lowbit_iu4 {

struct ConvertedPack {
    weight::LowbitPack pack;
    weight::PackCheckpoint checkpoint;
};
// Throws std::invalid_argument (naming the pack or the model) when the pack is not bound to this exact file.
[[nodiscard]] std::unique_ptr<ConvertedPack> open_converted_pack(const std::string& pack, const std::string& model_path);
// The pack's strix.q4_g64 rows of `name` relaid into `copy` (core::onfly::copy_bytes(n, k) bytes); false: not in the pack.
// Throws std::invalid_argument when the pack holds `name` with another shape, storage or source.
[[nodiscard]] bool converted_copy(const ConvertedPack& converted, const std::string& name, std::uint32_t n, std::uint32_t k,
                                  std::vector<std::uint8_t>& copy);
// Owns `device` (hipMalloc on `allocation_device`); the last release synchronises that device, then frees it (snapshots
// keep the backing through submission). A failed fence keeps the allocation and says so.
[[nodiscard]] std::shared_ptr<void> device_copy_backing(void* device, int allocation_device);

}  // namespace strix::lowbit_iu4
