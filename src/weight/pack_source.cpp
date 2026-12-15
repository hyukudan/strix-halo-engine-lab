#include "strix/weight/pack_source.hpp"

#include "core/iu4_onfly.hpp"
#include "core/sha256.hpp"
#include "cpu/core/widen.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/serve/json.hpp"
#include "strix/weight/confined_file.hpp"
#include "strix/weight/formats/exl3_dense.hpp"
#include "strix/weight/formats/fp8_block.hpp"
#include "strix/weight/formats/microscaled.hpp"
#include "strix/weight_pack.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <iterator>
#include <limits>
#include <set>

namespace strix::weight {
namespace {
const Status ok{Error::ok, {}};

void append(core::Sha256& hash, const Digest256& digest) {
    hash.update(digest.bytes.data(), digest.bytes.size());
}

Digest256 matrix_digest(PackMatrixSource::Encoding encoding, const Digest256& codes, const Digest256& scales,
                        std::span<const Byte> amax = {}, std::span<const Byte> denominator = {}) {
    if (encoding == PackMatrixSource::Encoding::bf16) return codes;
    constexpr std::string_view tag = "strix-pack-source/v1";
    core::Sha256 hash;
    hash.update(tag.data(), tag.size());
    constexpr char kinds[] = "-mfnxeqgb";
    const char kind = kinds[static_cast<std::size_t>(encoding)];
    hash.update(&kind, 1);
    append(hash, codes);
    append(hash, scales);
    if (!amax.empty()) hash.update(amax.data(), amax.size());
    if (!denominator.empty()) hash.update(denominator.data(), denominator.size());
    return {hash.finish()};
}

// A row window of a larger matrix hashes its position in that matrix as well as the source bytes.
Digest256 windowed_digest(const PackMatrixSource& source, const Digest256& whole) {
    if (!source.matrix_rows) return whole;
    constexpr std::string_view tag = "strix-pack-source-window/v1";
    core::Sha256 hash;
    hash.update(tag.data(), tag.size());
    append(hash, whole);
    for (const std::uint64_t value : {static_cast<std::uint64_t>(source.row_order), std::uint64_t{source.first_row},
                                      std::uint64_t{source.rows}, std::uint64_t{source.matrix_rows}}) {
        std::array<std::uint8_t, 8> le{};
        for (unsigned i = 0; i < le.size(); ++i) le[i] = static_cast<std::uint8_t>(value >> (i * 8U));
        hash.update(le.data(), le.size());
    }
    return {hash.finish()};
}

// The trellis width K (bits per weight) a ring payload of this geometry encodes; 0 when it is not a whole 1..8.
unsigned exl3_bits(std::size_t rows, std::size_t columns, std::uint64_t ring_bytes) {
    if (rows == 0 || columns == 0 || rows % exl3_dense::kBlock || columns % exl3_dense::kBlock) return 0;
    const std::uint64_t per_bit = (rows / 16U) * (columns / 16U) * 32U;
    if (ring_bytes % per_bit) return 0;
    const auto bits = ring_bytes / per_bit;
    return bits >= 1U && bits <= 8U ? static_cast<unsigned>(bits) : 0U;
}

Status bind_exl3(const PackCheckpoint& checkpoint, const RawTensor& tensor, PackMatrixSource& out) {
    constexpr std::string_view suffix = ".trellis";
    const auto base = std::string_view(tensor.name).substr(0, tensor.name.size() - suffix.size());
    if (tensor.wire_dtype != "I16" && tensor.wire_dtype != "U16")
        return {Error::unknown_format, tensor.name + ": expected I16 or U16 trellis rings"};
    if (tensor.shape.rank != 3U || tensor.shape.dims[0] == 0 || tensor.shape.dims[1] == 0)
        return {Error::unsupported_shape, tensor.name + ": expected a nonempty rank-3 [in/16, out/16, 16*K] trellis"};
    const auto width = tensor.shape.dims[2];
    if (width % 16U != 0U || width / 16U < 1U || width / 16U > 8U)
        return {Error::unsupported_shape, tensor.name + ": trellis width must be 16*K with K in 1..8"};
    constexpr std::uint64_t limit = std::numeric_limits<std::size_t>::max() / sizeof(float) / 16U;
    const auto columns = tensor.shape.dims[0] * 16U, rows = tensor.shape.dims[1] * 16U;
    if (tensor.shape.dims[0] > limit || tensor.shape.dims[1] > limit || rows > limit * 16U / columns)
        return {Error::unsupported_shape, tensor.name + ": matrix size overflow"};
    if (rows % exl3_dense::kBlock || columns % exl3_dense::kBlock)
        return {Error::unsupported_shape, tensor.name + ": dense form needs whole 128-element blocks"};
    if (tensor.payload.range.bytes != tensor.shape.dims[0] * tensor.shape.dims[1] * width * 2U)
        return {Error::malformed, tensor.name + ": trellis payload disagrees with its shape"};
    const auto* suh = checkpoint.find(std::string(base) + ".suh");
    const auto* svh = checkpoint.find(std::string(base) + ".svh");
    if (!suh || !svh) return {Error::malformed, tensor.name + ": missing .suh or .svh scale tensor"};
    if (suh->wire_dtype != "F16" || svh->wire_dtype != "F16" || suh->shape.rank != 1U || svh->shape.rank != 1U ||
        suh->shape.dims[0] != columns || svh->shape.dims[0] != rows)
        return {Error::malformed, tensor.name + ": .suh / .svh must be F16 vectors of the input / output width"};
    out = PackMatrixSource{PackMatrixSource::Encoding::exl3, static_cast<std::size_t>(rows),
                           static_cast<std::size_t>(columns), tensor.payload, suh->payload};
    out.output_scales = svh->payload;
    return ok;
}

Status decode_exl3(const PackMatrixSource& source, std::vector<float>& out, Digest256* digest_out) {
    const auto bits = exl3_bits(source.rows, source.columns, source.codes.range.bytes);
    if (!bits || source.matrix_rows || source.first_row || source.scales.range.bytes != 2U * source.columns ||
        source.output_scales.range.bytes != 2U * source.rows)
        return {Error::malformed, "EXL3 source payload disagrees with matrix geometry"};
    std::vector<std::uint8_t> rings(static_cast<std::size_t>(source.codes.range.bytes));
    std::vector<std::uint8_t> suh_bytes(static_cast<std::size_t>(source.scales.range.bytes));
    std::vector<std::uint8_t> svh_bytes(static_cast<std::size_t>(source.output_scales.range.bytes));
    if (const auto s = read_slice(source.codes, std::as_writable_bytes(std::span(rings))); !s) return s;
    if (const auto s = read_slice(source.scales, std::as_writable_bytes(std::span(suh_bytes))); !s) return s;
    if (const auto s = read_slice(source.output_scales, std::as_writable_bytes(std::span(svh_bytes))); !s) return s;
    const auto halves = [](const std::vector<std::uint8_t>& bytes) {
        std::vector<std::uint16_t> values(bytes.size() / 2U);
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<std::uint16_t>(bytes[2U * i] | (std::uint32_t{bytes[2U * i + 1U]} << 8U));
        return values;
    };
    const auto suh = halves(suh_bytes), svh = halves(svh_bytes);
    try {
        out = exl3_dense::dense_rows({rings, suh, svh, static_cast<unsigned>(source.columns),
                                      static_cast<unsigned>(source.rows), bits});
    } catch (const std::exception& error) {
        return {Error::malformed, error.what()};
    }
    if (digest_out)
        *digest_out = matrix_digest(PackMatrixSource::Encoding::exl3, digest_bytes(std::as_bytes(std::span(rings))),
                                    digest_bytes(std::as_bytes(std::span(suh_bytes))), std::as_bytes(std::span(svh_bytes)));
    return ok;
}
}  // namespace

Status PackCheckpoint::open(const std::string& path, PackCheckpoint& out) {
    namespace fs = std::filesystem;
    try {
        PackCheckpoint result;
        fs::path input(path);
        if (fs::is_directory(input)) input /= "model.safetensors.index.json";
        const bool gguf = input.extension() == ".gguf";
        const auto add_shard = [&](std::shared_ptr<const Source> source) -> Status {
            TensorIndex index;
            if (const auto s = gguf ? index_gguf(source, index) : index_safetensors(source, index); !s)
                return {s.code, source->shard_name() + ": " + s.detail};
            result.tensors_.insert(result.tensors_.end(), std::make_move_iterator(index.tensors.begin()),
                                   std::make_move_iterator(index.tensors.end()));
            result.shards_.push_back(std::move(source));
            return ok;
        };
        if (input.extension() == ".json") {
            const ConfinedDirectory directory(input.has_parent_path() ? input.parent_path() : fs::path("."));
            result.manifest_ = directory.open(input.filename());
            if (result.manifest_->size() > kSafetensorsManifestMaxBytes)
                return {Error::malformed, "safetensors manifest exceeds 64 MiB"};
            std::string json(static_cast<std::size_t>(result.manifest_->size()), '\0');
            if (const auto s = result.manifest_->read({0, json.size()}, std::as_writable_bytes(std::span(json))); !s)
                return s;
            std::set<std::string> shards;
            {
                const auto manifest = serve::parse_json_unique(json);
                const auto* weights = manifest.find("weight_map");
                if (!weights || weights->as_object().empty()) return {Error::malformed, "empty weight_map"};
                for (const auto& pair : weights->as_object()) {
                    const auto& name = pair.second.as_string();
                    if (!safetensors_shard_name_ok(name))
                        return {Error::malformed, "invalid safetensors shard name: " + name};
                    shards.insert(name);
                }
            }
            for (const auto& shard : shards)
                if (const auto s = add_shard(directory.open(shard)); !s) return s;
            std::vector<std::string> owners;
            owners.reserve(result.tensors_.size());
            for (const auto& tensor : result.tensors_) owners.push_back(tensor.payload.source->shard_name());
            std::vector<SafetensorsManifestEntry> entries;
            entries.reserve(result.tensors_.size());
            for (std::size_t i = 0; i < owners.size(); ++i) {
                const auto& tensor = result.tensors_[i];
                entries.push_back({tensor.name, owners[i], tensor.payload.range.bytes});
            }
            if (const auto s = validate_safetensors_manifest(entries, json); !s) return s;
        } else if (gguf) {
            const auto split = weight_pack::gguf_parts(input.string());
            if (split.size() > 1U) {
                std::vector<fs::path> parts;
                parts.reserve(split.size());
                for (const auto& p : split) parts.emplace_back(p);
                return open_parts(parts, out);
            }
            std::shared_ptr<const Source> source;
            if (const auto s = open_source(input.string(), source, input.filename().string()); !s) return s;
            if (const auto s = add_shard(std::move(source)); !s) return s;
        } else {
            std::shared_ptr<const Source> source;
            if (const auto s = open_source(input.string(), source, input.filename().string()); !s) return s;
            if (const auto s = add_shard(std::move(source)); !s) return s;
        }
        std::ranges::sort(result.tensors_, {}, &RawTensor::name);
        out = std::move(result);
        return ok;
    } catch (const std::exception& error) {
        return {Error::malformed, error.what()};
    }
}

Status PackCheckpoint::open_parts(std::span<const std::filesystem::path> parts, PackCheckpoint& out) {
    if (parts.empty()) return {Error::malformed, "checkpoint has no parts"};
    if (parts.size() == 1U) return open(parts.front().string(), out);
    try {
        PackCheckpoint result;
        for (const auto& part : parts) {
            if (part.extension() != ".gguf")
                return {Error::unknown_format, part.string() + ": multi-part checkpoints must be GGUF shards"};
            std::shared_ptr<const Source> source;
            if (const auto s = open_source(part.string(), source, part.filename().string()); !s) return s;
            TensorIndex index;
            if (const auto s = index_gguf(source, index); !s)
                return {s.code, source->shard_name() + ": " + s.detail};
            result.tensors_.insert(result.tensors_.end(), std::make_move_iterator(index.tensors.begin()),
                                   std::make_move_iterator(index.tensors.end()));
            result.shards_.push_back(std::move(source));
        }
        std::ranges::sort(result.tensors_, {}, &RawTensor::name);
        for (std::size_t i = 1; i < result.tensors_.size(); ++i)
            if (result.tensors_[i].name == result.tensors_[i - 1U].name)
                return {Error::malformed, "duplicate tensor across GGUF parts: " + result.tensors_[i].name};
        out = std::move(result);
        return ok;
    } catch (const std::exception& error) {
        return {Error::malformed, error.what()};
    }
}

const RawTensor* PackCheckpoint::find(std::string_view name) const {
    const auto it = std::ranges::lower_bound(tensors_, name, {}, &RawTensor::name);
    return it != tensors_.end() && it->name == name ? &*it : nullptr;
}

Status PackCheckpoint::digest(Digest256& out) const {
    if (shards_.empty()) return {Error::stale_source, "checkpoint is not open"};
    const auto fingerprint = [](const auto& source, auto& value) {
        return digest_slice({source, {0, source->size()}}, value);
    };
    if (!manifest_) {
        if (shards_.size() == 1U) return fingerprint(shards_.front(), out);
        constexpr std::string_view tag = "strix-pack-sharded-gguf/v1";
        core::Sha256 hash;
        hash.update(tag.data(), tag.size());
        Digest256 shard_digest{};
        for (const auto& shard : shards_) {
            if (const auto s = fingerprint(shard, shard_digest); !s) return s;
            append(hash, shard_digest);
        }
        out = {hash.finish()};
        return ok;
    }
    constexpr std::string_view tag = "strix-pack-sharded-checkpoint/v1";
    core::Sha256 hash;
    hash.update(tag.data(), tag.size());
    Digest256 digest{};
    if (const auto s = fingerprint(manifest_, digest); !s) return s;
    append(hash, digest);
    // The manifest names every shard. Digest order is lexicographic by name.
    for (const auto& shard : shards_) {
        if (const auto s = fingerprint(shard, digest); !s) return s;
        append(hash, digest);
    }
    out = {hash.finish()};
    return ok;
}

Status PackMatrixSource::bind(const PackCheckpoint& checkpoint, const RawTensor& tensor, PackMatrixSource& out) {
    if (tensor.name.ends_with(".trellis")) return bind_exl3(checkpoint, tensor, out);
    auto logical_rows = tensor.shape.dims[0], logical_columns = tensor.shape.dims[1];
    const bool mxfp4 = tensor.wire_dtype == "I8";
    const bool fp8 = tensor.wire_dtype == "F8_E4M3" || tensor.wire_dtype == "F8_E4M3FN";
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (tensor.shape.rank != 2 || logical_rows == 0 || logical_columns == 0 || logical_columns > limit / (mxfp4 ? 2U : 1U))
        return {Error::unsupported_shape, tensor.name + ": expected nonempty rank-2 matrix"};
    if (mxfp4) logical_columns *= 2U;
    if (logical_rows > limit / logical_columns) return {Error::unsupported_shape, tensor.name + ": matrix size overflow"};
    PackMatrixSource result{Encoding::bf16, static_cast<std::size_t>(logical_rows), static_cast<std::size_t>(logical_columns),
                            tensor.payload, {}};
    constexpr std::uint32_t kGgmlQ8_0 = 8U;
    constexpr std::uint32_t kGgmlBf16 = 30U;
    if (tensor.wire_dtype.empty() && tensor.wire_type == kGgmlQ8_0) {  // GGUF Q8_0 (index_gguf leaves wire_dtype empty)
        if (result.columns % 32U != 0U || tensor.payload.range.bytes != result.rows * (result.columns / 32U) * 34U)
            return {Error::malformed, tensor.name + ": Q8_0 payload disagrees with its shape"};
        result.encoding = Encoding::q8_0;
        out = std::move(result);
        return ok;
    }
    if (tensor.wire_dtype.empty() && tensor.wire_type == kGgmlBf16) {  // GGUF BF16 (GGML_TYPE_BF16 = 30)
        if (tensor.payload.range.bytes != result.rows * result.columns * sizeof(std::uint16_t))
            return {Error::malformed, tensor.name + ": BF16 payload disagrees with its shape"};
        result.encoding = Encoding::bf16;
        out = std::move(result);
        return ok;
    }
    if (mxfp4 || fp8) {
        using Block = BlockScaledE4M3<128, 128, float>;
        using Block32 = BlockScaledE4M3<32, 32, std::uint8_t>;
        // The scale plane is "<name>_scale_inv", or the sibling "<module>.scale" of a "<module>.weight" (the released
        // DeepSeek-V4.1-Flash layout: FP4 experts with one E8M0 per 32 columns of a row, FP8 linears with one E8M0
        // per 32 x 32 block). Both multiply the codes.
        constexpr std::string_view weight = ".weight";
        const auto* scale = checkpoint.find(tensor.name + "_scale_inv");
        if (!scale && tensor.name.ends_with(weight))
            scale = checkpoint.find(tensor.name.substr(0, tensor.name.size() - weight.size()) + ".scale");
        const bool e8m0_blocks = fp8 && scale && scale->wire_dtype == "F8_E8M0";
        const auto scale_rows = mxfp4 ? logical_rows : e8m0_blocks ? Block32::scale_rows(result.rows) : Block::scale_rows(result.rows);
        const auto scale_columns = mxfp4 ? logical_columns / 32U
                                 : e8m0_blocks ? Block32::scale_columns(result.columns) : Block::scale_columns(result.columns);
        if (!scale || scale->shape.rank != 2 || scale->wire_dtype != (mxfp4 || e8m0_blocks ? "F8_E8M0" : "F32") ||
            scale->shape.dims[0] != scale_rows || scale->shape.dims[1] != scale_columns ||
            scale->payload.range.bytes != scale_rows * scale_columns * (mxfp4 || e8m0_blocks ? 1U : 4U) ||
            (mxfp4 && logical_columns % 32U != 0U))
            return {Error::malformed, tensor.name + ": incompatible or missing scale tensor (_scale_inv or .scale)"};
        if (tensor.payload.range.bytes != (mxfp4 ? logical_rows * (logical_columns / 2U) : logical_rows * logical_columns))
            return {Error::malformed, tensor.name + ": code payload disagrees with its shape"};
        result.encoding = mxfp4 ? Encoding::mxfp4 : e8m0_blocks ? Encoding::fp8_block32 : Encoding::fp8_block;
        result.scales = scale->payload;
    } else if (tensor.wire_dtype != "BF16" && !(tensor.wire_dtype.empty() && tensor.wire_type == kGgmlBf16)) {
        // GGUF BF16 (index_gguf leaves wire_dtype empty) is the same little-endian payload as a safetensors BF16 matrix.
        return {Error::unknown_format, tensor.name + ": expected BF16, MXFP4, block E4M3 or GGUF Q8_0 / BF16"};
    }
    out = std::move(result);
    return ok;
}

Status bind_pack_bank(const PackCheckpoint& checkpoint, const RawTensor& tensor, microscaled::RowOrder order,
                      microscaled::ExpertSlabView& out) {
    using namespace microscaled;
    const auto invalid = [&] { return Status{Error::unsupported_shape, tensor.name + ": invalid microscaled expert bank"}; };
    const bool nv = tensor.wire_dtype == "U8";
    if ((!nv && tensor.wire_dtype != "F8_E4M3") || tensor.shape.rank != 3U)
        return {Error::unknown_format, tensor.name + ": expected rank-3 NVFP4 or MXFP8 code plane"};
    const auto [experts, rows, encoded, unused] = tensor.shape.dims;
    (void)unused;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (experts == 0 || rows == 0 || encoded == 0 || experts > limit || rows > limit || encoded > limit / 2U)
        return invalid();
    const auto columns = encoded * (nv ? 2U : 1U);
    const auto block = nv ? kNvfp4BlockColumns : kMxfp8BlockColumns;
    if (rows > limit / sizeof(float) / columns || columns % block != 0) return invalid();
    const auto* scale = checkpoint.find(tensor.name + "_scale");
    if (!scale || scale->wire_dtype != (nv ? "F8_E4M3" : "U8") || scale->shape.rank != 3U ||
        scale->shape.dims != std::array<std::uint64_t, 4>{experts, rows, columns / block, 0})
        return {Error::malformed, tensor.name + ": incompatible or missing scale plane"};
    ExpertSlabView bank{nv ? MatrixFormat::nvfp4 : MatrixFormat::mxfp8, order, static_cast<std::size_t>(experts),
                        static_cast<std::size_t>(rows), static_cast<std::size_t>(columns),
                        tensor.payload, scale->payload, {}, {}};
    if (nv) {
        const auto* amax = checkpoint.find(tensor.name + "_amax");
        const auto* denominator = checkpoint.find(tensor.name + "_outer_scale_denominator");
        if (!amax || !denominator || amax->wire_dtype != "F32" || denominator->wire_dtype != "F32" ||
            amax->extents != std::vector<std::uint64_t>{experts} || denominator->extents != std::vector<std::uint64_t>{1})
            return {Error::malformed, tensor.name + ": incompatible or missing NVFP4 outer-scale planes"};
        bank.amax = amax->payload;
        bank.denominator = denominator->payload;
    }
    MatrixView check;
    if (const auto status = bank.matrix(0, check); !status) return status;
    out = std::move(bank);
    return ok;
}

Status pack_expert(const microscaled::ExpertSlabView& bank, std::size_t expert, PackMatrixSource& out) {
    microscaled::MatrixView matrix;
    if (const auto status = bank.matrix(expert, matrix); !status) return status;
    const auto encoding = matrix.format == microscaled::MatrixFormat::nvfp4 ?
        PackMatrixSource::Encoding::nvfp4 : PackMatrixSource::Encoding::mxfp8;
    out = {encoding, matrix.rows, matrix.columns, matrix.codes, matrix.block_scales,
           matrix.amax, matrix.denominator, bank.row_order};
    return ok;
}

std::string packed_expert_name(std::string_view bank, std::size_t expert) {
    return std::string(bank) + "#" + std::to_string(expert);
}

Status pack_gguf_expert(const RawTensor& bank, std::size_t expert, PackMatrixSource& out) {
    const auto block = ggml_dequant::geometry(bank.wire_type);
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (!bank.wire_dtype.empty() || !block || !bank.payload.source || bank.shape.rank != 3U)
        return {Error::unsupported_shape, bank.name + ": expected a supported rank-3 GGUF bank"};
    const auto experts = bank.shape.dims[0], rows = bank.shape.dims[1], cols = bank.shape.dims[2];
    if (expert >= experts || cols == 0U || cols > limit || rows == 0U || rows > limit / cols ||
        cols % block->block_elements != 0U)
        return {Error::unsupported_shape, bank.name + ": invalid expert or matrix dimensions"};
    const auto bytes = rows * (cols / block->block_elements) * block->block_bytes;
    const auto range = bank.payload.range;
    if (range.bytes % bytes != 0U || range.bytes / bytes != experts ||
        range.offset > bank.payload.source->size() || range.bytes > bank.payload.source->size() - range.offset)
        return {Error::malformed, bank.name + ": GGUF bank payload disagrees with its shape"};
    out = {PackMatrixSource::Encoding::gguf_expert, static_cast<std::size_t>(rows), static_cast<std::size_t>(cols),
           {bank.payload.source, {range.offset + expert * bytes, bytes}}, {}};
    out.ggml_type = bank.wire_type;
    return ok;
}

Status resolve_pack_matrix(const PackCheckpoint& checkpoint, std::string_view name, PackMatrixSource& out) {
    if (const auto* tensor = checkpoint.find(name)) return PackMatrixSource::bind(checkpoint, *tensor, out);
    const auto hash = name.rfind('#');
    if (hash != std::string_view::npos && hash + 1U < name.size()) {
        std::size_t expert = 0;
        const auto first = name.data() + hash + 1U, last = name.data() + name.size();
        const auto [end, error] = std::from_chars(first, last, expert);
        if (error == std::errc{} && end == last && (*first != '0' || last - first == 1))
            if (const auto* bank = checkpoint.find(name.substr(0, hash))) return pack_gguf_expert(*bank, expert, out);
    }
    return {Error::unsupported_shape, "checkpoint lacks " + std::string(name)};
}

static Digest256 gguf_expert_digest(std::uint32_t type, const Digest256& raw) {
    const std::array<Byte, 4> dtype{static_cast<Byte>(type), static_cast<Byte>(type >> 8U),
                                    static_cast<Byte>(type >> 16U), static_cast<Byte>(type >> 24U)};
    return matrix_digest(PackMatrixSource::Encoding::gguf_expert, raw, digest_bytes({}), dtype);
}

Status PackMatrixSource::digest(Digest256& out) const {
    Digest256 raw{}, scale{};
    if (const auto s = digest_slice(codes, raw); !s) return s;
    if (encoding == Encoding::gguf_expert) {
        out = gguf_expert_digest(ggml_type, raw);
        return ok;
    }
    if (encoding == Encoding::q8_0) scale = digest_bytes({});  // the scales live in the blocks: no separate plane
    else if (encoding != Encoding::bf16)
        if (const auto s = digest_slice(scales, scale); !s) return s;
    if (encoding == Encoding::exl3) {
        std::vector<Byte> svh(static_cast<std::size_t>(output_scales.range.bytes));
        if (const auto s = read_slice(output_scales, svh); !s) return s;
        out = matrix_digest(encoding, raw, scale, svh);
        return ok;
    }
    if (encoding == Encoding::nvfp4) {
        std::array<Byte, 4> max{}, divisor{};
        if (const auto s = read_slice(amax, max); !s) return s;
        if (const auto s = read_slice(denominator, divisor); !s) return s;
        out = windowed_digest(*this, matrix_digest(encoding, raw, scale, max, divisor));
    } else if (encoding == Encoding::mxfp8) out = windowed_digest(*this, matrix_digest(encoding, raw, scale));
    else out = matrix_digest(encoding, raw, scale);
    return ok;
}

Status PackMatrixSource::bind(const microscaled::MatrixView& view, microscaled::RowOrder order,
                              std::size_t first, std::size_t count, PackMatrixSource& out) {
    if (count == 0 || first > view.rows || count > view.rows - first || view.columns == 0 ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(float) / view.columns ||
        !microscaled::detail::valid_row_order(order, view.rows) ||
        (view.format != microscaled::MatrixFormat::nvfp4 && view.format != microscaled::MatrixFormat::mxfp8))
        return {Error::unsupported_shape, "invalid source matrix row slice"};
    out = {view.format == microscaled::MatrixFormat::nvfp4 ? Encoding::nvfp4 : Encoding::mxfp8,
           count, view.columns, view.codes, view.block_scales, view.amax, view.denominator, order, first, first == 0 && count == view.rows ? 0 : view.rows};
    return ok;
}

Status PackMatrixSource::decode(std::vector<float>& out, Digest256* digest_out) const {
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (!rows || !columns || columns > limit || rows > limit / columns)
        return {Error::unsupported_shape, "invalid pack source matrix geometry"};
    if (encoding == Encoding::exl3) return decode_exl3(*this, out, digest_out);
    const auto count = rows * columns;
    const auto total_rows = matrix_rows ? matrix_rows : rows;
    if (first_row > total_rows || rows > total_rows - first_row ||
        (matrix_rows && encoding != Encoding::nvfp4 && encoding != Encoding::mxfp8) ||
        (total_rows != rows && total_rows > limit / columns))
        return {Error::unsupported_shape, "invalid pack source row window"};
    const auto stored = total_rows * columns;
    if (encoding == Encoding::gguf_expert) {
        const auto block = ggml_dequant::geometry(ggml_type);
        if (!block || columns % block->block_elements || scales.range.bytes)
            return {Error::malformed, "invalid GGUF expert format or geometry"};
        const auto row_bytes = ggml_dequant::row_bytes(ggml_type, columns);
        if (codes.range.bytes != rows * row_bytes)
            return {Error::malformed, "GGUF expert payload disagrees with its shape"};
        std::vector<Byte> raw(rows * row_bytes);
        if (const auto s = read_slice(codes, raw); !s) return s;
        std::vector<float> matrix(count);
        for (std::size_t row = 0; row < rows; ++row)
            ggml_dequant::dequantize_row(ggml_type, std::span(raw).subspan(row * row_bytes, row_bytes),
                                         std::span(matrix).subspan(row * columns, columns));
        if (digest_out) *digest_out = gguf_expert_digest(ggml_type, digest_bytes(raw));
        out = std::move(matrix);
        return ok;
    }
    using Block = BlockScaledE4M3<128, 128, float>;
    using Block32 = BlockScaledE4M3<32, 32, std::uint8_t>;
    if ((encoding == Encoding::bf16 && (codes.range.bytes != 2U * count || scales.range.bytes)) ||
        (encoding == Encoding::q8_0 && (columns % 32U || codes.range.bytes != count / 32U * 34U || scales.range.bytes)) ||
        (encoding == Encoding::mxfp4 && (columns % 32U || codes.range.bytes != count / 2U ||
                                         scales.range.bytes != count / 32U)) ||
        (encoding == Encoding::fp8_block && (codes.range.bytes != count ||
                 scales.range.bytes != 4U * Block::scale_rows(rows) * Block::scale_columns(columns))) ||
        (encoding == Encoding::fp8_block32 && (codes.range.bytes != count ||
                 scales.range.bytes != Block32::scale_rows(rows) * Block32::scale_columns(columns))) ||
        (encoding == Encoding::nvfp4 && (columns % microscaled::kNvfp4BlockColumns || codes.range.bytes != stored / 2U ||
                                         scales.range.bytes != stored / microscaled::kNvfp4BlockColumns)) ||
        (encoding == Encoding::mxfp8 && (columns % microscaled::kMxfp8BlockColumns || codes.range.bytes != stored ||
                                         scales.range.bytes != stored / microscaled::kMxfp8BlockColumns)))
        return {Error::malformed, "pack source payload disagrees with matrix geometry"};
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(codes.range.bytes));
    std::vector<std::uint8_t> scale(static_cast<std::size_t>(scales.range.bytes));
    if (const auto s = read_slice(codes, std::as_writable_bytes(std::span(raw))); !s) return s;
    if (!scale.empty())
        if (const auto s = read_slice(scales, std::as_writable_bytes(std::span(scale))); !s) return s;
    std::vector<float> matrix(count);
    if (encoding == Encoding::bf16) {
        ::strix::cpu::widen_bf16(raw.data(), matrix.data(), matrix.size());
    } else if (encoding == Encoding::q8_0) {
        for (std::size_t b = 0; b < count / 32U; ++b) {
            const auto* block = raw.data() + b * 34U;
            const float d = core::onfly::f16_bits_to_f32(static_cast<std::uint16_t>(block[0] | (block[1] << 8U)));
            for (std::size_t j = 0; j < 32U; ++j)
                matrix[b * 32U + j] = d * static_cast<float>(static_cast<std::int8_t>(block[2U + j]));
        }
    } else if (encoding == Encoding::mxfp4) {
        try {
            for (std::size_t row = 0; row < rows; ++row)
                microscaled::decode_mxfp4_row(std::span(raw).subspan(row * (columns / 2U), columns / 2U),
                                             std::span(scale).subspan(row * (columns / 32U), columns / 32U),
                                             std::span(matrix).subspan(row * columns, columns));
        } catch (const std::invalid_argument& e) {
            return {Error::malformed, e.what()};
        }
    } else if (encoding == Encoding::nvfp4 || encoding == Encoding::mxfp8) {
        const bool nv = encoding == Encoding::nvfp4;
        std::array<Byte, 4> max{}, divisor{};
        if (nv) {
            if (const auto status = read_slice(amax, max); !status) return status;
            if (const auto status = read_slice(denominator, divisor); !status) return status;
        }
        const auto code_stride = nv ? columns / 2U : columns;
        const auto scale_stride = columns / (nv ? microscaled::kNvfp4BlockColumns : microscaled::kMxfp8BlockColumns);
        try {
            for (std::size_t r = 0; r < rows; ++r) {
                const auto physical = microscaled::physical_row(row_order, total_rows, first_row + r);
                const auto rc = std::span(raw).subspan(physical * code_stride, code_stride);
                const auto rs = std::span(scale).subspan(physical * scale_stride, scale_stride);
                const auto dst = std::span(matrix).subspan(r * columns, columns);
                if (nv) microscaled::decode_nvfp4_row(rc, rs, decode_f32_le(max.data()), decode_f32_le(divisor.data()), dst);
                else microscaled::decode_mxfp8_row(rc, rs, dst);
            }
        } catch (const std::invalid_argument& error) { return {Error::malformed, error.what()}; }
        if (digest_out)
            *digest_out = windowed_digest(
                *this, matrix_digest(encoding, digest_bytes(std::as_bytes(std::span(raw))),
                                     digest_bytes(std::as_bytes(std::span(scale))),
                                     nv ? std::span<const Byte>(max) : std::span<const Byte>{},
                                     nv ? std::span<const Byte>(divisor) : std::span<const Byte>{}));
        out = std::move(matrix);
        return ok;
    } else if (encoding == Encoding::fp8_block32) {
        // A NaN scale (E8M0 255) or code (S.1111.111) is not a weight: refuse it instead of coding it.
        for (const auto code : scale)
            if (code == 0xffU) return {Error::malformed, "FP8 block scale must be finite E8M0"};
        for (const auto code : raw)
            if (scalar_float::e4m3_is_nan(code)) return {Error::malformed, "FP8 block code must be finite E4M3"};
        const Block32 fp8(raw, scale, rows, columns);
        for (std::size_t row = 0; row < rows; ++row)
            fp8.decode_row(row, std::span(matrix).subspan(row * columns, columns));
    } else {
        std::vector<float> scales_f32(scale.size() / 4U);
        for (std::size_t i = 0; i < scales_f32.size(); ++i)
            scales_f32[i] = decode_f32_le(reinterpret_cast<const Byte*>(scale.data()) + i * 4U);
        const Block fp8(raw, scales_f32, rows, columns);
        for (std::size_t row = 0; row < rows; ++row)
            fp8.decode_row(row, std::span(matrix).subspan(row * columns, columns));
    }
    if (digest_out)
        *digest_out = matrix_digest(encoding, digest_bytes(std::as_bytes(std::span(raw))),
                                             digest_bytes(std::as_bytes(std::span(scale))));
    out = std::move(matrix);
    return ok;
}

}  // namespace strix::weight
