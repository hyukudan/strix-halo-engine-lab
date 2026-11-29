// Strix pack expert matrices as the device launches read them (moe_core/microscaled_r1_sp_launch.hpp): an SP3 gate_up
// and an SP2 down matrix are encoded, published in a pack, opened and mapped; the blob (16-byte tensor header, then the
// payload) addressed by SpTensorView decodes every weight, through the lane chunk trait, bit-identically to the
// reference decoder and to the encoder's dequantised output. The header carries the bit width the launch dispatches on.
#include "moe_core/expert_sp_chunk.hpp"
#include "strix/weight/host_lowbit.hpp"
#include "strix/weight/lowbit_pack.hpp"
#include "strix/weight/pack_source.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace sp = wei::sp;
using strix::moe_core::ExpertSpChunk;
using strix::moe_core::SpTensorView;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Encoded {
    sp::Header header;
    std::vector<std::uint8_t> payload;
    std::vector<float> dequant;
    std::size_t rows, columns;
};

template <unsigned Bits>
Encoded encode(std::mt19937& rng, std::size_t rows, std::size_t columns) {
    using S = sp::Storage<Bits>;
    std::normal_distribution<float> normal(0.0F, 0.04F);
    std::vector<float> w(rows * columns);
    for (auto& x : w) x = normal(rng);
    Encoded e;
    e.rows = rows;
    e.columns = columns;
    e.header = sp::make_header<S>(w.data(), rows, columns, sp::default_table<Bits>());
    e.payload.resize(rows * S::row_bytes(columns));
    e.dequant.resize(rows * columns);
    sp::encode_rows<S>(w.data(), rows, columns, e.header, e.payload.data(), e.dequant.data());
    return e;
}

// Every weight of the blob through SpTensorView + the lane chunk trait == sp::decode == the encoder's dequant.
template <unsigned Bits>
void check_blob(const std::vector<std::uint8_t>& blob, const Encoded& e, const char* what) {
    using S = sp::Storage<Bits>;
    using Trait = ExpertSpChunk<Bits>;
    check(blob[1] == Bits, what);  // header byte 1: the width the launch dispatches on
    const auto view = SpTensorView<Bits>::from_blob(blob.data(), e.columns);
    bool same = true;
    for (std::size_t row = 0; row < e.rows; ++row) {
        for (std::size_t k = 0; k < e.columns; k += Trait::kColumns) {
            const auto* block = view.block(row, k);
            const unsigned g = static_cast<unsigned>(k / Trait::kColumns) % Trait::kGroupsPerBlock;
            // the 128-column superblock start, as load_chunk addresses it
            const auto* start = view.block(row, k - k % 128U);
            same &= block == start;
            const auto chunk = Trait::load(start, g);
            const auto scaled = Trait::scaled(view.table, chunk.scale, view.base);
            for (unsigned j = 0; j < Trait::kColumns; ++j) {
                const float got = Trait::value(chunk, scaled, j);
                const float ref = sp::decode<S>(start, g * Trait::kColumns + j, e.header);
                const float dq = e.dequant[row * e.columns + k + j];
                same &= std::bit_cast<std::uint32_t>(got) == std::bit_cast<std::uint32_t>(ref) &&
                        std::bit_cast<std::uint32_t>(got) == std::bit_cast<std::uint32_t>(dq);
            }
        }
    }
    check(same, what);
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    const auto gate_up = encode<3>(rng, 16, 256);  // gate rows then up rows of one matrix, one table
    const auto down = encode<2>(rng, 8, 384);
    std::vector<wei::Byte> source_bytes(2U * 256U, wei::Byte{7});
    const wei::Slice codes{wei::memory_source(source_bytes), {0, source_bytes.size()}};
    const wei::PackMatrixSource source{wei::PackMatrixSource::Encoding::bf16, 2, 128, codes, {}};
    wei::Digest256 digest{};
    check(bool(source.digest(digest)), "source digest");
    const auto file = (std::filesystem::temp_directory_path() / "moe_sp_expert_blob.lp").string();
    std::filesystem::remove(file);
    const std::array<std::string_view, 2> names{"e.gate_up", "e.down"};
    {
        wei::LowbitPackWriter writer(digest, file, names);
        writer.add("e.gate_up", wei::kSP3WeightStorage, gate_up.rows, gate_up.columns, digest, gate_up.payload,
                   gate_up.header);
        writer.add("e.down", wei::kSP2WeightStorage, down.rows, down.columns, digest, down.payload, down.header);
        check(bool(writer.finish()), "publish");
    }
    wei::LowbitPack pack;
    check(bool(wei::LowbitPack::open_host(file, digest, pack)) && bool(pack.verify_identity()), "open");
    const auto blob_of = [&](std::string_view name, std::vector<std::uint8_t>& blob) {
        const auto* entry = pack.entry(name);
        wei::MappedBytes mapped;
        if (!entry || !entry->sp_header || !pack.map_tensor(name, mapped)) return false;
        blob.assign(sp::kHeaderBytes, 0);
        entry->sp_header->write(blob.data());
        const auto* p = reinterpret_cast<const std::uint8_t*>(mapped.bytes.data());
        blob.insert(blob.end(), p, p + mapped.bytes.size());
        return true;
    };
    std::vector<std::uint8_t> blob;
    check(blob_of("e.gate_up", blob), "map gate_up");
    check(blob.size() == sp::kHeaderBytes + gate_up.payload.size(), "gate_up blob bytes");
    check_blob<3>(blob, gate_up, "SP3 gate_up blob decode");
    check(blob_of("e.down", blob), "map down");
    check_blob<2>(blob, down, "SP2 down blob decode");
    std::filesystem::remove(file);
    if (failures != 0) return 1;
    std::cout << "moe_sp_expert_blob_tests ok\n";
    return 0;
}
