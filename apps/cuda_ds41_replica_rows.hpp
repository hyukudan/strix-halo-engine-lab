#pragma once

#include <array>
#include <span>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::ds41::replica_serve {

// Keep all three files at the last accepted batch boundary on a short write.
class QualificationRows {
    std::array<std::ofstream, 3> files_;
    std::array<std::string, 3> paths_;
    std::array<std::uintmax_t, 3> committed_{};

public:
    void open(const std::string& base) {
        paths_ = {base + ".logits.f32", base + ".tokens.u32", base + ".greedy.u32"};
        committed_ = {};
        for (std::size_t i = 0; i < files_.size(); ++i) {
            files_[i].open(paths_[i], std::ios::binary | std::ios::trunc);
            if (!files_[i]) throw std::runtime_error("cannot open qualification dump");
        }
    }

    template<class Transaction, class Result, class Gate>
    auto accept(Transaction& transaction, std::initializer_list<std::uint32_t> rows, const Result& result, Gate&& gate) {
        return accept(transaction, std::span(rows.begin(), rows.size()), result, gate);
    }

    // The result owns the batch until the transaction and Engram gates accept.
    template<class Transaction, class Result, class Gate>
    auto accept(Transaction& transaction, std::span<const std::uint32_t> rows, const Result& result, Gate&& gate) {
        transaction.end(static_cast<std::uint32_t>(rows.size()));
        const auto boundary = std::chrono::steady_clock::now();
        gate(result);
        append(rows, result);
        return boundary;
    }

private:
    template<class Result>
    void append(std::span<const std::uint32_t> rows, const Result& result) {
        if (!files_[0].is_open()) return;
        if (result.logits.size() != rows.size() * 129280 || result.tokens.size() != rows.size())
            throw std::runtime_error("qualification dump needs full raw logits");
        const std::array<const void*, 3> data{result.logits.data(), rows.data(), result.tokens.data()};
        const std::array<std::size_t, 3> bytes{result.logits.size() * sizeof(float), rows.size() * sizeof(std::uint32_t),
                                               result.tokens.size() * sizeof(std::uint32_t)};
        for (std::size_t i = 0; i < files_.size(); ++i) {
            if (!files_[i].write(static_cast<const char*>(data[i]), static_cast<std::streamsize>(bytes[i])).flush()) {
                for (auto& f : files_) f.close();
                for (std::size_t j = 0; j < files_.size(); ++j)
                    std::filesystem::resize_file(paths_[j], committed_[j]);
                throw std::runtime_error("qualification dump write failed");
            }
        }
        for (std::size_t i = 0; i < files_.size(); ++i) committed_[i] += bytes[i];
    }

public:
    void close() {
        for (auto& f : files_) {
            f.close();
            if (!f) throw std::runtime_error("qualification dump close failed");
        }
    }
};

}  // namespace strix::ds41::replica_serve
