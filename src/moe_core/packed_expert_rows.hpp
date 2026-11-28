#pragma once

#include "core/weight_decode.hpp"
#include "moe_core/grouped_strixpack.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace strix::moe_core {

// One checked SP2 replacement for every matrix in the caller's routed expert inventory.
// Keep the checked file open and stage one resident matrix at a time.
class PackedExpertRows {
public:
    template <class Expected>
    PackedExpertRows(const std::string& checkpoint, const std::string& path, std::string_view role,
                     std::size_t matrix_count, std::size_t rows, std::size_t columns, const Expected& expected) {
        require(weight::PackCheckpoint::open(checkpoint, checkpoint_));
        weight::Digest256 digest{};
        require(checkpoint_.digest(digest));
        require(weight::LowbitPack::open_host(path, digest, pack_));
        if (pack_.version() != weight::PackVersion::checked || pack_.entries().size() != matrix_count)
            throw std::runtime_error("resident expert pack requires a complete checked sidecar");
        for (const auto& entry : pack_.entries()) {
            if (entry.storage != weight::kSP2WeightStorage || entry.coding.role != role ||
                entry.rows != rows || entry.columns != columns || !expected(entry.tensor))
                throw std::runtime_error("unexpected resident expert pack entry: " + entry.tensor);
        }
        require(pack_.verify_identity());
    }

    [[nodiscard]] std::vector<std::uint8_t> sp2_image(std::string_view name) const {
        const auto* entry = pack_.entry(name);
        const auto* raw = checkpoint_.find(name);
        if (!entry || !raw) throw std::runtime_error("missing resident expert: " + std::string(name));
        weight::PackMatrixSource source;
        require(weight::PackMatrixSource::bind(checkpoint_, *raw, source));
        if (source.encoding != weight::PackMatrixSource::Encoding::mxfp4)
            throw std::runtime_error("resident expert source is not MXFP4: " + std::string(name));
        grouped_strixpack::Matrix matrix;
        require(matrix.load(pack_, *entry, source));
        namespace wd = core::weight_decode;
        const auto view = matrix.view();
        std::vector<std::uint8_t> image(view.rows * wd::sp2_row_bytes(view.columns));
        if (!wd::pack_sp2_rows(view.header, view.rows, view.columns, view.bytes, image))
            throw std::runtime_error("invalid SP2 row image: " + std::string(name));
        return image;
    }

private:
    static void require(const weight::Status& status) {
        if (!status) throw std::runtime_error(status.detail);
    }

    weight::PackCheckpoint checkpoint_;
    weight::LowbitPack pack_;
};

}  // namespace strix::moe_core
