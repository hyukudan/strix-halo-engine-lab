#pragma once

#include "strix/weight/admission.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/microscaled_matrix.hpp"

#include <filesystem>
#include <span>

namespace strix::weight {

// One file (safetensors or GGUF), a split multi-part GGUF, a checkpoint directory, or its safetensors index JSON.
// Opening indexes headers only; content identity is an explicit full checkpoint read.
class PackCheckpoint {
public:
    static Status open(const std::string& path, PackCheckpoint& out);
    // Open an explicit ordered list of GGUF parts (or a single file/directory when parts.size() == 1).
    static Status open_parts(std::span<const std::filesystem::path> parts, PackCheckpoint& out);
    [[nodiscard]] const std::vector<RawTensor>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] const RawTensor* find(std::string_view name) const;
    Status digest(Digest256& out, unsigned threads = 1) const;

private:
    std::shared_ptr<const Source> manifest_;
    std::vector<std::shared_ptr<const Source>> shards_;
    std::vector<RawTensor> tensors_;  // sorted by name
};

struct PackMatrixSource {
    // q8_0: a GGUF Q8_0 matrix (ggml type 8, rows of K/32 blocks of 34 bytes: FP16 d, 32 int8), codes = the whole
    // payload, no separate scale plane; value = float(d) * q (exact in FP32), the engines' Q8_0 dequantisation.
    // fp8_block32: E4M3 codes [rows, columns] with one E8M0 scale per 32 x 32 block ("<module>.scale" of a
    // "<module>.weight", F8_E8M0 [ceil(rows / 32), ceil(columns / 32)]); value = e4m3(code) * 2^(scale - 127).
    // mxfp4 (I8 [rows, columns / 2], two E2M1 codes per byte, low nibble first, one E8M0 per 32 columns of a row)
    // binds its scale plane as "<name>_scale_inv" or as that sibling "<module>.scale".
    // int4_g128: compressed-tensors symmetric INT4 group-128 pack-quantized matrix (I32 [rows, columns / 8], 8 nibbles
    // per word, signed value = nibble - 8, with BF16/F16/F32 scales [rows, columns / 128] in "<base>.weight_scale" or
    // fused rank-3 bank "*_packed" + "*_scale").
    enum class Encoding { bf16, mxfp4, fp8_block, nvfp4, mxfp8, exl3, q8_0, gguf_expert, fp8_block32, int4_g128 };
    Encoding encoding{};
    std::size_t rows{}, columns{};
    Slice codes{}, scales{};
    Slice amax{}, denominator{};
    microscaled::RowOrder row_order{};
    // Row window of a larger microscaled matrix: `rows` logical rows starting at `first_row`
    // of a matrix with `matrix_rows` rows (0 means the window is the whole matrix).
    std::size_t first_row{}, matrix_rows{};
    // exl3 (a third-party trellis linear, formats/exl3_dense.hpp): `codes` are the trellis rings (input-tile-major,
    // 32 * K bytes per 16 x 16 tile, K = stored width / 16), `scales` the binary16 input scales suh (one per column)
    // and `output_scales` the binary16 output scales svh (one per row). rows = outputs, columns = inputs, both whole
    // 128-element blocks. decode() returns the dense FP32 weight the device computes. A tensor "<base>.trellis" binds
    // together with "<base>.suh" and "<base>.svh".
    Slice output_scales{};
    std::uint32_t ggml_type{};
    // Scale element type for fp8_block (F32 / BF16 / F16; none defaults to F32 for legacy struct literals) and
    // int4_g128 (F32 / BF16 / F16).
    int4_g128::ScaleDtype scale_dtype{};

    static Status bind(const PackCheckpoint&, const RawTensor&, PackMatrixSource&);
    static Status bind(const microscaled::MatrixView&, microscaled::RowOrder, std::size_t first,
                       std::size_t count, PackMatrixSource&);
    // When requested, hash the exact bytes already staged for this decode.
    Status decode(std::vector<float>& out, Digest256* digest = nullptr) const;
    Status digest(Digest256& out) const;
};

// Bind one rank-3 microscaled expert bank by its checkpoint plane names.
Status bind_pack_bank(const PackCheckpoint&, const RawTensor&, microscaled::RowOrder,
                      microscaled::ExpertSlabView&);
Status pack_expert(const microscaled::ExpertSlabView&, std::size_t expert, PackMatrixSource&);
// Bind one rank-3 fused compressed-tensors INT4 g128 expert bank ("*_packed" I32 [E, rows, cols/8] + "*_scale").
struct Int4G128BankView {
    std::size_t experts{}, rows{}, columns{};
    Slice codes{}, scales{};
    int4_g128::ScaleDtype scale_dtype{};
};
Status bind_int4_g128_bank(const PackCheckpoint&, const RawTensor&, Int4G128BankView&);
Status pack_int4_g128_expert(const Int4G128BankView&, std::size_t expert, PackMatrixSource&);
Status pack_int4_g128_expert_rows(const Int4G128BankView&, std::size_t expert, std::size_t first_row,
                                  std::size_t row_count, PackMatrixSource&);
// GGUF banks are indexed in logical [expert, output, input] order.
Status pack_gguf_expert(const RawTensor&, std::size_t expert, PackMatrixSource&);
// Exact matrix names take precedence over the canonical bank#expert spelling.
Status resolve_pack_matrix(const PackCheckpoint&, std::string_view name, PackMatrixSource&);
std::string packed_expert_name(std::string_view bank, std::size_t expert);

}  // namespace strix::weight
