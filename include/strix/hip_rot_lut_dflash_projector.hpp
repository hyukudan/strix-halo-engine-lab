#pragma once
// The device half of --dflash-rot-lut: optional rot-lut4-g32-v1 / rot-lut6-g32-v1 images of the block drafter's
// projection matrices (strix/weight/rot_lut_pack.hpp), behind the drafter's PackedProjector interface
// (strix/spec/dflash/packed_projector.hpp) and launched through the compiled rot-lut unit
// (strix/hip_rot_lut_launcher.hpp). The pack is a sidecar coded from the drafter's own checkpoint: admission compares
// the checkpoint digest, and the entries replace the BF16 matrices they name, which the drafter then does not upload.
//
// Schedule by the rows of one call (the input rows M of the projection):
//   M <= kRotLutIntegerRows   pack_a8 once per distinct input, then the integer evaluation per matrix
//                             (rows_valu / tile_iu8: one numerical identity);
//   M >  kRotLutIntegerRows   pack_f16 once per distinct input, then tile_f16 per matrix (the FP16 tensor step, its
//                             own identity): a wide context pass decodes each weight tile once for all its rows.
// The two schedules are different numerical identities of the same pack. The drafter only proposes, so a target id
// never depends on which one ran; the record line states the pack tag and the row rule.
//
// Admission: every entry of the pack names fc.weight or a layer linear of the config with that matrix's shape, and a
// layer is replaced whole (all seven linears) or not at all. Anything else is refused at load.
//
// An entry point does not build this directly: strix/spec/dflash/rot_lut_projector.hpp opens it from the resolved
// --dflash-rot-lut choice (the named pack or one discovered beside the drafter).
//
// It binds a compiled launcher (the unit that includes it links strix_hip_rot_lut); it holds no kernel and nothing
// of one model (the shapes come from the drafter's config). HIP only. Home: shared (strix::dflash_rot_lut), beside
// the other device halves of the rot-lut launcher (strix/hip_rot_lut_family.hpp, strix/hip_rot_lut_binding.hpp).
#include "strix/hip_rot_lut_launcher.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/dflash/linears.hpp"
#include "strix/spec/dflash/packed_projector.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/rot_lut_pack.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::dflash_rot_lut {

inline constexpr unsigned kRotLutIntegerRows = 16U;
inline constexpr std::string_view kFcName = "fc.weight";

// [outputs, inputs] of a layer linear of the drafter.
struct Shape {
    std::uint32_t outputs = 0U, inputs = 0U;
};
[[nodiscard]] inline Shape linear_shape(const spec::dflash::Config& c, spec::dflash::LayerLinear role) {
    using spec::dflash::LayerLinear;
    const std::uint32_t query = c.heads * c.head_dim, kv = c.kv_heads * c.head_dim;
    switch (role) {
    case LayerLinear::q: return {query, c.hidden};
    case LayerLinear::k:
    case LayerLinear::v: return {kv, c.hidden};
    case LayerLinear::o: return {c.hidden, query};
    case LayerLinear::gate:
    case LayerLinear::up: return {c.intermediate, c.hidden};
    case LayerLinear::down: return {c.hidden, c.intermediate};
    }
    return {};
}

class Projector final : public spec::dflash::PackedProjector {
public:
    // SHA-256 of the drafter checkpoint a pack must have been coded from (a full read of that file).
    [[nodiscard]] static weight::Digest256 checkpoint_digest(const std::filesystem::path& checkpoint_path) {
        weight::Digest256 checkpoint{};
        weight::PackCheckpoint file;
        require(weight::PackCheckpoint::open(checkpoint_path.string(), file));
        require(file.digest(checkpoint));
        return checkpoint;
    }

    // pack: the sidecar; checkpoint: the drafter's model.safetensors the pack was coded from.
    Projector(const std::filesystem::path& pack_path, const std::filesystem::path& checkpoint_path,
              const spec::dflash::Config& config)
        : Projector(pack_path, checkpoint_digest(checkpoint_path), config) {}

    // The same admission against an already computed checkpoint digest (several candidate packs, one read).
    Projector(const std::filesystem::path& pack_path, const weight::Digest256& checkpoint,
              const spec::dflash::Config& config)
        : layers_(config.layers) {
        if (const auto refusal = hip_rot_lut::tensor_schedules_refusal(); !refusal.empty())
            throw std::invalid_argument("--dflash-rot-lut: " + std::string(refusal));
        std::shared_ptr<const weight::LowbitPack> pack;
        require(weight::rot_lut::open_pack(pack_path.string(), checkpoint, pack, summary_));
        std::uint32_t widest = 0U;
        for (const auto& entry : pack->entries()) {
            weight::rot_lut::PackMatrix matrix;
            require(weight::rot_lut::bind_matrix(*pack, entry.tensor, matrix));
            widest = std::max(widest, matrix.columns);
            auto& slot = admit(config, entry.tensor, matrix.rows, matrix.columns);
            if (slot) throw std::invalid_argument("--dflash-rot-lut: " + entry.tensor + " is coded twice");
            slot = std::make_unique<hip_rot_lut::DeviceMatrix>(hip_rot_lut::DeviceMatrix::upload(matrix));
            device_bytes_ += slot->device_bytes();
            replaced_.push_back(entry.tensor);
        }
        for (unsigned layer = 0U; layer < config.layers; ++layer) {
            std::size_t bound = 0U;
            for (const auto& matrix : layers_[layer]) bound += matrix ? 1U : 0U;
            if (bound != 0U && bound != layers_[layer].size())
                throw std::invalid_argument("--dflash-rot-lut: layer " + std::to_string(layer) +
                                            " is coded in part (a layer is replaced whole)");
        }
        if (replaced_.empty()) throw std::invalid_argument("--dflash-rot-lut: the pack has no entry");
        // The A8 pack of the widest short-row call, so no short-row call allocates or waits: a drafter pass recorded
        // into a graph (the padded context tail and the layer rows stay at or under kRotLutIntegerRows) records none.
        codes_.allocate(hip_rot_lut::a8_code_words(kRotLutIntegerRows, widest) * sizeof(std::uint32_t));
        scales_.allocate(hip_rot_lut::a8_scales(kRotLutIntegerRows, widest) * sizeof(float));
        std::fprintf(stderr, "strix-dflash-rot-lut/v1 tag=%s matrices=%zu device_bytes=%llu integer_rows_max=%u "
                     "wide_schedule=tile_f16\n", summary_.tag.c_str(), replaced_.size(),
                     static_cast<unsigned long long>(device_bytes_), kRotLutIntegerRows);
    }

    [[nodiscard]] std::span<const std::string> replaced() const noexcept override { return replaced_; }
    [[nodiscard]] std::string_view identity() const noexcept override { return summary_.tag; }
    [[nodiscard]] bool holds_layer(unsigned layer) const noexcept override {
        return layer < layers_.size() && static_cast<bool>(layers_[layer].front());
    }
    [[nodiscard]] bool holds_fc() const noexcept override { return static_cast<bool>(fc_); }

    void project_layer(unsigned layer, const float* input, unsigned width, unsigned rows,
                       std::span<const LayerOutput> outputs, void* stream) override {
        if (!holds_layer(layer)) throw std::logic_error("--dflash-rot-lut: the layer is not held");
        calls_.clear();
        for (const auto& out : outputs) {
            const auto& matrix = layers_[layer][static_cast<std::size_t>(out.role)]->view();
            if (matrix.rows != out.outputs) throw std::logic_error("--dflash-rot-lut: a linear has another output width");
            calls_.push_back({&matrix, out.output});
        }
        project(input, width, rows, static_cast<hipStream_t>(stream));
    }
    void project_fc(const float* input, unsigned width, unsigned rows, unsigned outputs, float* output,
                    void* stream) override {
        if (!fc_ || fc_->view().rows != outputs) throw std::logic_error("--dflash-rot-lut: fc.weight is not held");
        calls_.assign(1U, Call{&fc_->view(), output});
        project(input, width, rows, static_cast<hipStream_t>(stream));
    }

private:
    using Slot = std::unique_ptr<hip_rot_lut::DeviceMatrix>;
    struct Call {
        const hip_rot_lut::MatrixView* matrix;
        float* output;
    };
    // Device words of one input pack. Growth waits for the stream: a queued launch may still read the old pack.
    class Words {
    public:
        Words() = default;
        Words(const Words&) = delete;
        Words& operator=(const Words&) = delete;
        ~Words() {
            if (data_) (void)hipFree(data_);
        }
        // At construction (nothing queued reads the pack yet): no stream wait.
        void allocate(std::size_t bytes) {
            if (data_ || bytes == 0U) throw std::logic_error("--dflash-rot-lut: the input pack is already allocated");
            check(hipMalloc(&data_, bytes), "allocate a rot-lut input pack");
            bytes_ = bytes;
        }
        [[nodiscard]] void* reserve(std::size_t bytes, hipStream_t stream) {
            if (bytes <= bytes_) return data_;
            check(hipStreamSynchronize(stream), "wait for queued rot-lut launches");
            if (data_) (void)hipFree(data_);
            data_ = nullptr;
            bytes_ = 0U;
            check(hipMalloc(&data_, bytes), "allocate a rot-lut input pack");
            bytes_ = bytes;
            return data_;
        }

    private:
        void* data_ = nullptr;
        std::size_t bytes_ = 0U;
    };

    static void require(const weight::Status& status) {
        if (!status) throw std::invalid_argument("--dflash-rot-lut: " + status.detail);
    }
    static void check(hipError_t status, const char* what) {
        if (status != hipSuccess)
            throw std::runtime_error(std::string("--dflash-rot-lut: ") + what + ": " + hipGetErrorString(status));
    }

    [[nodiscard]] Slot& admit(const spec::dflash::Config& c, const std::string& name, std::uint32_t rows,
                              std::uint32_t columns) {
        if (name == kFcName) {
            if (rows != c.hidden || columns != c.tap_width())
                throw std::invalid_argument("--dflash-rot-lut: fc.weight is not [hidden][taps * hidden]");
            return fc_;
        }
        for (unsigned layer = 0U; layer < c.layers; ++layer)
            for (std::size_t i = 0U; i < layers_[layer].size(); ++i) {
                const auto role = static_cast<spec::dflash::LayerLinear>(i);
                if (name != spec::dflash::layer_linear_name(layer, role)) continue;
                const auto shape = linear_shape(c, role);
                if (rows != shape.outputs || columns != shape.inputs)
                    throw std::invalid_argument("--dflash-rot-lut: " + name + " has another shape in the config");
                return layers_[layer][i];
            }
        throw std::invalid_argument("--dflash-rot-lut: " + name + " is not a projection this drafter replaces");
    }

    // One input [rows][width] against calls_. The raw FP32 products are stored; the drafter rounds them.
    void project(const float* input, unsigned width, unsigned rows, hipStream_t stream) {
        if (rows == 0U || width == 0U || width % 256U != 0U)
            throw std::invalid_argument("--dflash-rot-lut: the input is not rows of 256-blocks");
        for (const auto& call : calls_)
            if (call.matrix->columns != width || call.output == nullptr)
                throw std::logic_error("--dflash-rot-lut: a matrix does not take this input");
        if (rows > kRotLutIntegerRows) {
            auto* half = static_cast<std::uint16_t*>(
                half_.reserve(std::size_t{rows} * width * sizeof(std::uint16_t), stream));
            check(hip_rot_lut::pack_f16(input, rows, width, half, stream), "pack the FP16 input");
            for (const auto& call : calls_)
                check(hip_rot_lut::tile_f16(*call.matrix, half, rows, call.output, stream), "tile_f16");
            return;
        }
        auto* codes = static_cast<std::uint32_t*>(
            codes_.reserve(hip_rot_lut::a8_code_words(rows, width) * sizeof(std::uint32_t), stream));
        auto* scales = static_cast<float*>(scales_.reserve(hip_rot_lut::a8_scales(rows, width) * sizeof(float), stream));
        check(hip_rot_lut::pack_a8(input, rows, width, codes, scales, stream), "pack the A8 input");
        for (const auto& call : calls_)
            check(hip_rot_lut::integer(*call.matrix, codes, scales, rows, call.output, stream), "integer rows");
    }

    std::vector<std::array<Slot, spec::dflash::kLayerLinearNames.size()>> layers_;
    Slot fc_;
    std::vector<std::string> replaced_;
    weight::rot_lut::PackSummary summary_;
    std::uint64_t device_bytes_ = 0U;
    std::vector<Call> calls_;
    Words codes_, scales_, half_;
};

}  // namespace strix::dflash_rot_lut
