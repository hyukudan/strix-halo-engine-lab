#pragma once
#include "strix/models/magi2/magi2_rank_pack.hpp"
#include "strix/models/magi2/magi2_safetensors_loader.hpp"
#include <fstream>

namespace strix::magi2::packing {
namespace fs = std::filesystem;
using safetensors::TensorView;
using safetensors::require;
using Bank = std::array<TensorView, 4>;

// One sequential destination per disk. Verification replays the producer
// against the existing bytes and also rejects trailing data.
class Output {
    std::fstream stream_;
    bool verify_;
    std::vector<char> check_;
public:
    Bytes cursor{};
    Output(const fs::path& path, bool verify) : verify_(verify) {
        stream_.exceptions(std::ios::badbit | std::ios::failbit);
        stream_.open(path, std::ios::binary | (verify ? std::ios::in : std::ios::out));
    }
    void append(std::span<const char> bytes) {
        auto n = static_cast<std::streamsize>(bytes.size());
        if (verify_) {
            check_.resize(bytes.size());
            stream_.read(check_.data(), n);
            require(std::equal(bytes.begin(), bytes.end(), check_.begin()),
                    "pack mismatch in range starting at " + std::to_string(cursor));
        } else stream_.write(bytes.data(), n);
        cursor += bytes.size();
    }
    void finish(Bytes expected) {
        require(cursor == expected && (!verify_ || stream_.peek() == EOF), "wrong pack length");
        stream_.close();
    }
};

struct Source {
    std::map<fs::path, cuda::core::PositionedFile> files;
    void read(const TensorView& t, Bytes start, std::span<char> dst) {
        require(start <= t.size && dst.size() <= t.size - start, "short tensor");
        files.try_emplace(t.file, t.file).first->second.read_exact(t.offset + start, dst.size(), dst.data());
    }
};

inline void records(Source& src, Output& out, const Bank& bank, Bytes first, Bytes count) {
    std::vector<char> slot(slot_bytes);
    for (Bytes i = first; i < first + count; ++i) {
        for (std::size_t j = 0; j < bank.size(); ++j)
            src.read(bank[j], i * span_bytes[j], std::span(slot).subspan(slot_offsets[j], span_bytes[j]));
        out.append(slot);
    }
}
} // namespace strix::magi2::packing
