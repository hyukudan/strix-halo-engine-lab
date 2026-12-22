#pragma once
// Shared prefill wire join interface (host metadata + HIP dispatch).
//
// Reuses existing codec math and kernels verbatim:
//   - ExchangeFormat (f32, f16, bf16, i8b64, i6b64, i4b64):
//       metadata: src/xport/exchange_format.hpp
//       kernels:  src/xport/exchange_join_hip.hpp (enqueue_pack / enqueue_peer_sum)
//   - Incumbent int8_g256:
//       metadata: include/strix/pair/int8_g256_wire.hpp
//       kernels:  src/xport/int8_g256_wire_hip.hpp (enqueue_pack / enqueue_sum)
//
// Pure metadata/math helpers (wire_bytes, chunk_alignment, alignment rounding,
// tier checks, segment descriptor validation) are host-testable without HIP.
// The PrefillJoin HIP class and kernel dispatch are compiled only under __HIPCC__.
#include "exchange_format.hpp"
#include "strix/pair/int8_g256_wire.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "exchange_join_hip.hpp"
#include "int8_g256_wire_hip.hpp"
#endif

namespace strix::xport {

enum class PrefillWireKind : std::uint8_t {
    f32 = 0,
    f16 = 1,
    bf16 = 2,
    i8b64 = 3,
    i6b64 = 4,
    i4b64 = 5,
    int8_g256 = 6,
};

[[nodiscard]] inline constexpr const char* prefill_wire_name(PrefillWireKind kind) noexcept {
    switch (kind) {
    case PrefillWireKind::f32: return "f32";
    case PrefillWireKind::f16: return "f16";
    case PrefillWireKind::bf16: return "bf16";
    case PrefillWireKind::i8b64: return "i8b64";
    case PrefillWireKind::i6b64: return "i6b64";
    case PrefillWireKind::i4b64: return "i4b64";
    case PrefillWireKind::int8_g256: return "int8_g256";
    }
    return "unknown";
}

[[nodiscard]] inline constexpr bool prefill_wire_is_exchange_format(PrefillWireKind kind) noexcept {
    return kind != PrefillWireKind::int8_g256;
}

[[nodiscard]] inline constexpr ExchangeFormat to_exchange_format(PrefillWireKind kind) {
    switch (kind) {
    case PrefillWireKind::f32: return ExchangeFormat::f32;
    case PrefillWireKind::f16: return ExchangeFormat::f16;
    case PrefillWireKind::bf16: return ExchangeFormat::bf16;
    case PrefillWireKind::i8b64: return ExchangeFormat::i8b64;
    case PrefillWireKind::i6b64: return ExchangeFormat::i6b64;
    case PrefillWireKind::i4b64: return ExchangeFormat::i4b64;
    case PrefillWireKind::int8_g256:
        throw std::invalid_argument("prefill_join: int8_g256 is not an ExchangeFormat member");
    }
    throw std::invalid_argument("prefill_join: unknown PrefillWireKind");
}

[[nodiscard]] inline constexpr PrefillWireKind from_exchange_format(ExchangeFormat f) {
    switch (f) {
    case ExchangeFormat::f32: return PrefillWireKind::f32;
    case ExchangeFormat::f16: return PrefillWireKind::f16;
    case ExchangeFormat::bf16: return PrefillWireKind::bf16;
    case ExchangeFormat::i8b64: return PrefillWireKind::i8b64;
    case ExchangeFormat::i6b64: return PrefillWireKind::i6b64;
    case ExchangeFormat::i4b64: return PrefillWireKind::i4b64;
    }
    throw std::invalid_argument("prefill_join: unknown ExchangeFormat");
}

// Block-scaled exchange formats (and int8_g256) require TURBO; 16-bit formats require FAST+; f32 is always allowed.
[[nodiscard]] inline constexpr bool prefill_wire_requires_turbo(PrefillWireKind kind) noexcept {
    return kind == PrefillWireKind::i8b64 || kind == PrefillWireKind::i6b64 || kind == PrefillWireKind::i4b64 ||
           kind == PrefillWireKind::int8_g256;
}

// True when the pack kernel MUST track and report non-finite / out-of-range values via a device invalid counter.
[[nodiscard]] inline constexpr bool prefill_wire_uses_invalid_counter(PrefillWireKind kind) noexcept {
    if (!prefill_wire_is_exchange_format(kind)) return false;
    return exchange_pack_counts_invalid(to_exchange_format(kind));
}

// Byte size of one contiguous wire segment holding `elems` logical float elements.
[[nodiscard]] inline constexpr std::size_t prefill_wire_bytes(PrefillWireKind kind, std::size_t elems) {
    if (kind == PrefillWireKind::int8_g256) {
        return strix::pair::int8_g256_wire::wire_bytes(elems);
    }
    return exchange_payload_bytes(to_exchange_format(kind), 1U, elems);
}

// Minimum byte alignment for chunk/subchunk boundaries so no wire block is ever split across chunks.
//   i4b64:     36 bytes (4-byte scale + 32-byte 4-bit codes per 64 elements)
//   i6b64:     52 bytes (4-byte scale + 48-byte 6-bit codes per 64 elements)
//   i8b64:     68 bytes (4-byte scale + 64-byte 8-bit codes per 64 elements)
//   f16/bf16:   2 bytes
//   f32:        4 bytes
//   int8_g256:  4 bytes (4-byte word alignment; its scales trail the whole message, so it is sent whole rather than
//                        split per chunk)
[[nodiscard]] inline constexpr std::size_t prefill_wire_chunk_alignment(PrefillWireKind kind) noexcept {
    switch (kind) {
    case PrefillWireKind::i4b64: return dist::block_partials::kBlockBytes<4>;
    case PrefillWireKind::i6b64: return dist::block_partials::kBlockBytes<6>;
    case PrefillWireKind::i8b64: return dist::block_partials::kBlockBytes<8>;
    case PrefillWireKind::f16:
    case PrefillWireKind::bf16: return 2U;
    case PrefillWireKind::f32:
    case PrefillWireKind::int8_g256: return 4U;
    }
    return 4U;
}

[[nodiscard]] inline constexpr bool prefill_wire_is_chunk_aligned(PrefillWireKind kind, std::size_t bytes) noexcept {
    const std::size_t align = prefill_wire_chunk_alignment(kind);
    return align != 0U && (bytes % align) == 0U;
}

[[nodiscard]] inline constexpr std::size_t prefill_wire_align_up(std::size_t value, std::size_t alignment) noexcept {
    if (alignment <= 1U) return value;
    const std::size_t rem = value % alignment;
    return rem == 0U ? value : (value + (alignment - rem));
}

// Segment descriptors for 1- or 2-segment prefill pack and sum operations.
struct PrefillPackSegment {
    const float* src = nullptr;
    void* wire = nullptr;
    std::size_t elems = 0U;
};

struct PrefillSumSegment {
    const void* local = nullptr;
    const void* peer = nullptr;
    float* out = nullptr;
    std::size_t elems = 0U;
};

// Incumbent int8_g256 trait: keeps existing int8_g256 wire geometry and delegates directly to
// strix::xport::int8_g256_wire::{enqueue_pack, enqueue_sum} so incumbent callers retain identical bits/ISA.
struct Int8G256IncumbentTrait {
    static constexpr PrefillWireKind kKind = PrefillWireKind::int8_g256;
    static constexpr std::size_t kChunkAlignment = 4U;
    static constexpr bool kUsesInvalidCounter = false;

    [[nodiscard]] static constexpr std::size_t wire_bytes(std::size_t elems) noexcept {
        return strix::pair::int8_g256_wire::wire_bytes(elems);
    }

    [[nodiscard]] static constexpr std::size_t chunk_alignment() noexcept { return kChunkAlignment; }

#if defined(__HIPCC__)
    static hipError_t pack(hipStream_t stream, const float* src, void* wire, std::size_t elems) {
        return int8_g256_wire::enqueue_pack(src, static_cast<std::uint32_t*>(wire), elems, stream);
    }

    static hipError_t sum(hipStream_t stream, const void* local, const void* peer, float* out, std::size_t elems,
                          unsigned rank) {
        if ((elems % strix::pair::int8_g256_wire::kGroupElems) != 0U) {
            throw std::invalid_argument("prefill_join int8_g256: elems must be a multiple of 256 for sum");
        }
        const PeerOrder<const void*> order = peer_order(local, peer, rank);
        const std::size_t groups = strix::pair::int8_g256_wire::groups(elems);
        return int8_g256_wire::enqueue_sum(static_cast<const std::uint32_t*>(order.rank0),
                                           static_cast<const std::uint32_t*>(order.rank1), out, groups, stream);
    }
#endif
};

// Shared ExchangeFormat trait (including i4b64): delegates directly to src/xport/exchange_join_hip.hpp.
template<ExchangeFormat Format>
struct ExchangeFormatTrait {
    static constexpr ExchangeFormat kFormat = Format;
    static constexpr PrefillWireKind kKind = from_exchange_format(Format);
    static constexpr std::size_t kChunkAlignment = prefill_wire_chunk_alignment(kKind);
    static constexpr bool kUsesInvalidCounter = exchange_pack_counts_invalid(Format);

    [[nodiscard]] static constexpr std::size_t wire_bytes(std::size_t elems) {
        return exchange_payload_bytes(Format, 1U, elems);
    }

    [[nodiscard]] static constexpr std::size_t chunk_alignment() noexcept { return kChunkAlignment; }

#if defined(__HIPCC__)
    static hipError_t pack(hipStream_t stream, const float* src, void* wire, std::size_t elems, unsigned* invalid) {
        hip::PackArgs args{};
        args.wire = wire;
        args.source = src;
        args.elems = elems;
        args.invalid = invalid;
        return hip::enqueue_pack(Format, stream, args);
    }

    static hipError_t sum(hipStream_t stream, const void* local, const void* peer, float* out, const float* base,
                          std::size_t elems, unsigned rank) {
        const PeerOrder<const void*> order = peer_order(local, peer, rank);
        hip::PeerSumArgs args{};
        args.rank0 = order.rank0;
        args.rank1 = order.rank1;
        args.out = out;
        args.base = base;
        args.elems = elems;
        return hip::enqueue_peer_sum(Format, stream, args);
    }
#endif
};

#if defined(__HIPCC__)

// Header-only HIP prefill join wrapper.
// Owns wire kind selection, optional device invalid-value counter lifecycle, and 1- or 2-segment pack/sum dispatch.
class PrefillJoin {
  public:
    PrefillJoin() = default;

    explicit PrefillJoin(PrefillWireKind kind, unsigned rank = 0U, unsigned* borrowed_invalid = nullptr)
        : kind_(kind), rank_(rank), invalid_(borrowed_invalid), owns_invalid_(false) {
        if (rank_ > 1U) {
            throw std::invalid_argument("PrefillJoin: rank must be 0 or 1");
        }
    }

    ~PrefillJoin() noexcept { release_invalid(); }

    PrefillJoin(const PrefillJoin&) = delete;
    PrefillJoin& operator=(const PrefillJoin&) = delete;

    PrefillJoin(PrefillJoin&& other) noexcept
        : kind_(other.kind_), rank_(other.rank_), invalid_(other.invalid_), owns_invalid_(other.owns_invalid_) {
        other.invalid_ = nullptr;
        other.owns_invalid_ = false;
    }

    PrefillJoin& operator=(PrefillJoin&& other) noexcept {
        if (this != &other) {
            release_invalid();
            kind_ = other.kind_;
            rank_ = other.rank_;
            invalid_ = other.invalid_;
            owns_invalid_ = other.owns_invalid_;
            other.invalid_ = nullptr;
            other.owns_invalid_ = false;
        }
        return *this;
    }

    [[nodiscard]] PrefillWireKind kind() const noexcept { return kind_; }
    [[nodiscard]] unsigned rank() const noexcept { return rank_; }
    [[nodiscard]] bool uses_invalid_counter() const noexcept { return prefill_wire_uses_invalid_counter(kind_); }
    [[nodiscard]] unsigned* invalid_counter() const noexcept { return invalid_; }

    [[nodiscard]] std::size_t wire_bytes(std::size_t elems) const { return prefill_wire_bytes(kind_, elems); }
    [[nodiscard]] std::size_t chunk_alignment() const noexcept { return prefill_wire_chunk_alignment(kind_); }

    // Binds a caller-owned device invalid counter. The caller must zero-initialize `*counter` before first use
    // (or call reset_invalid(stream) before pack()).
    void bind_invalid_counter(unsigned* counter) noexcept {
        release_invalid();
        invalid_ = counter;
        owns_invalid_ = false;
    }

    void ensure_invalid_counter(hipStream_t stream) {
        if (!uses_invalid_counter()) return;
        if (invalid_ == nullptr) {
            if (hipMalloc(reinterpret_cast<void**>(&invalid_), sizeof(unsigned)) != hipSuccess) {
                throw std::runtime_error("PrefillJoin: failed to allocate device invalid counter");
            }
            owns_invalid_ = true;
            reset_invalid(stream);
        }
    }

    void reset_invalid(hipStream_t stream) {
        if (!uses_invalid_counter() || invalid_ == nullptr) return;
        const hipError_t err = stream != nullptr ? hipMemsetAsync(invalid_, 0, sizeof(unsigned), stream)
                                                 : hipMemset(invalid_, 0, sizeof(unsigned));
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("PrefillJoin: failed to zero invalid counter: ") +
                                     hipGetErrorString(err));
        }
    }

    // Packs 1 or 2 producer segments. For formats requiring an invalid counter (including i4b64),
    // ensures/validates `invalid_` is present and passes it to exchange_join_hip.hpp verbatim.
    // All segments are validated before any kernel launch.
    void pack(hipStream_t stream, std::span<const PrefillPackSegment> producers) {
        if (producers.empty() || producers.size() > 2U) {
            throw std::invalid_argument("PrefillJoin::pack: expected 1 or 2 producer segments");
        }
        for (const PrefillPackSegment& seg : producers) {
            if (seg.src == nullptr || seg.wire == nullptr) {
                throw std::invalid_argument("PrefillJoin::pack: null segment buffer");
            }
        }
        if (uses_invalid_counter() && invalid_ == nullptr) {
            ensure_invalid_counter(stream);
        }
        for (const PrefillPackSegment& seg : producers) {
            hipError_t err = hipSuccess;
            if (kind_ == PrefillWireKind::int8_g256) {
                err = Int8G256IncumbentTrait::pack(stream, seg.src, seg.wire, seg.elems);
            } else {
                const ExchangeFormat fmt = to_exchange_format(kind_);
                hip::PackArgs args{};
                args.wire = seg.wire;
                args.source = seg.src;
                args.elems = seg.elems;
                args.invalid = invalid_;
                err = hip::enqueue_pack(fmt, stream, args);
            }
            if (err != hipSuccess) {
                throw std::runtime_error(std::string("PrefillJoin::pack(") + prefill_wire_name(kind_) +
                                         "): " + hipGetErrorString(err));
            }
        }
    }

    // Sums 1 or 2 peer wire segments into `out` with optional `base` residual.
    // For int8_g256, `base` must be nullptr and `elems` a multiple of 256 (callers with fused residual adds keep
    // their incumbent kernel hook directly). All segments are validated before any kernel launch.
    void sum(hipStream_t stream, std::span<const PrefillSumSegment> out, const float* base = nullptr) {
        if (out.empty() || out.size() > 2U) {
            throw std::invalid_argument("PrefillJoin::sum: expected 1 or 2 output segments");
        }
        for (const PrefillSumSegment& seg : out) {
            if (seg.local == nullptr || seg.peer == nullptr || seg.out == nullptr) {
                throw std::invalid_argument("PrefillJoin::sum: null segment buffer");
            }
            if (kind_ == PrefillWireKind::int8_g256) {
                if (base != nullptr) {
                    throw std::invalid_argument(
                        "PrefillJoin::sum(int8_g256): non-null base residual requires caller's incumbent fused hook");
                }
                if ((seg.elems % strix::pair::int8_g256_wire::kGroupElems) != 0U) {
                    throw std::invalid_argument("prefill_join int8_g256: elems must be a multiple of 256 for sum");
                }
            }
        }
        std::size_t base_offset = 0U;
        for (const PrefillSumSegment& seg : out) {
            hipError_t err = hipSuccess;
            if (kind_ == PrefillWireKind::int8_g256) {
                err = Int8G256IncumbentTrait::sum(stream, seg.local, seg.peer, seg.out, seg.elems, rank_);
            } else {
                const ExchangeFormat fmt = to_exchange_format(kind_);
                const PeerOrder<const void*> order = peer_order(seg.local, seg.peer, rank_);
                hip::PeerSumArgs args{};
                args.rank0 = order.rank0;
                args.rank1 = order.rank1;
                args.out = seg.out;
                args.base = base != nullptr ? (base + base_offset) : nullptr;
                args.elems = seg.elems;
                err = hip::enqueue_peer_sum(fmt, stream, args);
            }
            if (err != hipSuccess) {
                throw std::runtime_error(std::string("PrefillJoin::sum(") + prefill_wire_name(kind_) +
                                         "): " + hipGetErrorString(err));
            }
            base_offset += seg.elems;
        }
    }

    // Reads back the device invalid counter on `stream`, resets it to 0, and throws if any non-finite / out-of-range
    // value was encountered during pack(). `stream` is mandatory so callers with non-blocking streams never race.
    void settle(hipStream_t stream) {
        if (!uses_invalid_counter() || invalid_ == nullptr) return;
        unsigned count = 0U;
        hipError_t err = hipSuccess;
        if (stream != nullptr) {
            err = hipMemcpyAsync(&count, invalid_, sizeof(unsigned), hipMemcpyDeviceToHost, stream);
            if (err == hipSuccess) err = hipStreamSynchronize(stream);
        } else {
            err = hipMemcpy(&count, invalid_, sizeof(unsigned), hipMemcpyDeviceToHost);
        }
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("PrefillJoin::settle(") + prefill_wire_name(kind_) +
                                     "): counter readback failed: " + hipGetErrorString(err));
        }
        reset_invalid(stream);
        if (count != 0U) {
            throw std::runtime_error(std::string("PrefillJoin::settle(") + prefill_wire_name(kind_) +
                                     "): pack encountered " + std::to_string(count) +
                                     " invalid (NaN/Inf or overflow) lane(s)");
        }
    }

  private:
    void release_invalid() noexcept {
        if (owns_invalid_ && invalid_ != nullptr) {
            (void)hipFree(invalid_);
        }
        invalid_ = nullptr;
        owns_invalid_ = false;
    }

    PrefillWireKind kind_ = PrefillWireKind::f32;
    unsigned rank_ = 0U;
    unsigned* invalid_ = nullptr;
    bool owns_invalid_ = false;
};

#endif  // defined(__HIPCC__)

}  // namespace strix::xport
