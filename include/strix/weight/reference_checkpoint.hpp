#pragma once
#include "strix/weight/pack_source.hpp"
#include "strix/weight/typed_slice.hpp"
#include <stdexcept>

namespace strix::weight {
inline void check_read(Status s) {
    if (!s)
        throw std::runtime_error(s.detail);
}

// Host references retain source slices and only widen the requested rows.
class ReferenceCheckpoint {
    PackCheckpoint checkpoint;

  public:
    using Shape = std::vector<std::uint64_t>;
    explicit ReferenceCheckpoint(const std::string &index) {
        check_read(PackCheckpoint::open(index, checkpoint));
    }
    const RawTensor &require(const std::string &key, const Shape &dims,
                             std::string_view type = "BF16") const {
        auto t = checkpoint.find(key);
        if (!t || t->wire_dtype != type || t->extents != dims)
            throw std::runtime_error("invalid tensor " + key);
        return *t;
    }
    // Stored bytes of every rank-2 tensor of one wire type whose name passes
    // the filter: the most a matrix cache of this checkpoint can hold.
    template <class Keep> std::uint64_t matrix_bytes(Keep keep, std::string_view type = "BF16") const {
        std::uint64_t total = 0;
        for (auto &t : checkpoint.tensors())
            if (t.extents.size() == 2 && t.wire_dtype == type && keep(t.name))
                total += t.payload.range.bytes;
        return total;
    }
    std::vector<float> dense(const std::string &key, const Shape &dims,
                             std::string_view type = "BF16") const {
        auto &t = require(key, dims, type);
        std::vector<float> out(t.payload.range.bytes / (type == "BF16" ? 2 : 4));
        check_read(read_float_slice(t, out));
        return out;
    }
    std::vector<float> embedding(const std::string &key, unsigned vocab, unsigned dim, unsigned id) const {
        if (id >= vocab)
            throw std::out_of_range(key);
        std::vector<float> out(dim);
        check_read(read_float_slice(require(key, {vocab, dim}), out, std::size_t(id) * dim));
        return out;
    }
};

// A fixed-stride planar source, mapped once. Views expire with their owner.
class PlanarFile {
    MappedBytes mapping;

  public:
    PlanarFile(const std::string &path, std::uint64_t expected) {
        std::shared_ptr<const Source> f;
        check_read(open_source(path, f));
        if (f->size() != expected)
            throw std::runtime_error("planar size mismatch");
        check_read(f->map({0, expected}, mapping));
    }
    std::span<const std::uint8_t> bytes() const {
        return {reinterpret_cast<const std::uint8_t *>(mapping.bytes.data()), mapping.bytes.size()};
    }
};
} // namespace strix::weight
