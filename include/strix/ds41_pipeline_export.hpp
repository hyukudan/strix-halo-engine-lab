#pragma once
// strix/ds41-pipeline-v1, the FRONT's side of a step: the device memory a cut's boundary reads, as ONE packed staging
// buffer. A FRONT backend queues one device-to-host copy per piece into a reusable (pinned) buffer at the piece's
// offset, waits for its stream once, and unpack_export builds the Boundary from the buffer: the same sections, byte for
// byte, as reading every piece with its own synchronous copy. The Boundary owns its bytes (copies out of the buffer),
// so the buffer is free for the next step as soon as unpack_export returns. Portable: no device code here.
#include "strix/attn/candidate_bits.hpp"
#include "strix/ds41_pipeline_wire.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::ds41::pipe {

enum class ExportKind : std::uint8_t {
    stream,       // rows x hc x hidden FP32: the residual streams after the last layer of the FRONT
    mix,          // rows x mix_floats FP32: the FFN site's mix of that layer
    kv,           // `count` KV entries of source `layer` from entry `first`
    idx_keys,     // the same entries' index keys
    topk_counts,  // rows x u32: the selection counts of index source `layer`
    topk_ids,     // rows x topk u32: its selected ids (a row's first count ids are sent)
    candidates,   // rows x candidate_bits::words(stride) u32: the candidate bit rows (sent as one byte per block)
};
struct ExportPiece {
    ExportKind kind = ExportKind::stream;
    std::uint32_t layer = 0;   // kv / idx_keys / topk_*: the source layer; candidates: the candidate source
    std::uint32_t first = 0;   // kv / idx_keys: first entry; candidates: blocks per row on the wire (the byte stride)
    std::uint32_t count = 0;   // kv / idx_keys: entries; else rows
    std::uint64_t offset = 0;  // in the packed buffer (8-byte aligned)
    std::uint64_t bytes = 0;   // device bytes to copy there (0: nothing to copy)
};
struct ExportLayout {
    std::uint32_t position = 0, rows = 0;
    std::vector<ExportPiece> pieces;  // in section order: stream, mix, each KV source (kv, idx_keys), each index source (counts, ids), candidates
    std::uint64_t bytes = 0;          // of the packed buffer
};

// The pieces of a step of `rows` rows at `position` over the cut of `plan`.
[[nodiscard]] inline ExportLayout export_layout(const BoundaryPlan& plan, const BoundaryGeometry& g, std::uint32_t position, std::uint32_t rows) {
    if (rows == 0U) throw std::invalid_argument("pipeline export: no rows");
    ExportLayout out;
    out.position = position;
    out.rows = rows;
    const auto add = [&](ExportKind kind, std::uint32_t layer, std::uint32_t first, std::uint32_t count, std::uint64_t bytes) {
        out.pieces.push_back({kind, layer, first, count, out.bytes, bytes});
        out.bytes += (bytes + 7U) & ~std::uint64_t{7};
    };
    add(ExportKind::stream, plan.cut - 1U, 0U, rows, g.stream_bytes_per_row() * rows);
    add(ExportKind::mix, plan.cut - 1U, 0U, rows, std::uint64_t{rows} * g.mix_floats() * 4U);
    for (const auto& s : plan.kv_sources) {
        const std::uint32_t first = position / s.ratio, n = (position + rows) / s.ratio - first;
        add(ExportKind::kv, s.layer, first, n, std::uint64_t{n} * g.kv_entry_bytes);
        add(ExportKind::idx_keys, s.layer, first, n, std::uint64_t{n} * g.idx_entry_bytes);
    }
    for (const auto& s : plan.topk_sources) {
        add(ExportKind::topk_counts, s.layer, 0U, rows, std::uint64_t{rows} * 4U);
        add(ExportKind::topk_ids, s.layer, 0U, rows, std::uint64_t{rows} * g.topk * 4U);
    }
    if (plan.candidate_source >= 0) {
        const std::uint32_t count = (position + rows) / plan.candidate_ratio;
        const std::uint32_t stride = (count + g.candidate_block - 1U) / g.candidate_block;
        add(ExportKind::candidates, static_cast<std::uint32_t>(plan.candidate_source), stride, rows,
            std::uint64_t{rows} * ::strix::attn::candidate_bits::words(stride) * sizeof(::strix::attn::candidate_bits::Word));
    }
    return out;
}

// The boundary of the step from its packed pieces (`packed`: at least layout.bytes) and the rows' token ids.
[[nodiscard]] inline Boundary unpack_export(const ExportLayout& layout, const BoundaryPlan& plan, const BoundaryGeometry& g,
                                            std::span<const std::uint32_t> tokens, std::span<const std::uint8_t> packed) {
    namespace bits = ::strix::attn::candidate_bits;
    if (packed.size() < layout.bytes) throw std::invalid_argument("pipeline export: the packed buffer is shorter than its layout");
    if (tokens.size() != layout.rows) throw std::invalid_argument("pipeline export: token count != rows");
    const std::uint32_t R = layout.rows;
    Boundary b;
    b.position = layout.position;
    b.rows = R;
    b.tokens.assign(tokens.begin(), tokens.end());
    const auto word = [&](const ExportPiece& p, std::size_t i) {
        std::uint32_t v = 0;
        std::memcpy(&v, packed.data() + p.offset + i * 4U, 4U);
        return v;
    };
    const ExportPiece* counts = nullptr;
    Section* kv = nullptr;
    for (const auto& p : layout.pieces) {
        const std::uint8_t* at = packed.data() + p.offset;
        switch (p.kind) {
        case ExportKind::stream:
            b.stream.resize(static_cast<std::size_t>(p.bytes / 4U));
            if (p.bytes != 0U) std::memcpy(b.stream.data(), at, static_cast<std::size_t>(p.bytes));
            break;
        case ExportKind::mix:
            b.sections.push_back({SectionKind::mix_ffn, plan.cut - 1U, 0U, R, std::vector<std::uint8_t>(at, at + p.bytes)});
            break;
        case ExportKind::kv:
            b.sections.push_back({SectionKind::kv_entries, p.layer, p.first, p.count, std::vector<std::uint8_t>(at, at + p.bytes)});
            kv = &b.sections.back();
            break;
        case ExportKind::idx_keys:  // follows its source's KV piece: the section is the KV entries, then the index keys
            if (kv == nullptr || kv->layer != p.layer) throw std::logic_error("pipeline export: index keys without their KV piece");
            kv->bytes.insert(kv->bytes.end(), at, at + p.bytes);
            kv = nullptr;
            break;
        case ExportKind::topk_counts:
            counts = &p;
            break;
        case ExportKind::topk_ids: {  // per row: the count, then that many ids (little-endian u32)
            if (counts == nullptr || counts->layer != p.layer) throw std::logic_error("pipeline export: top-k ids without their counts");
            Section s{SectionKind::topk, p.layer, 0U, R, {}};
            for (std::uint32_t r = 0; r < R; ++r) {
                const std::uint32_t n = word(*counts, r);
                if (n > g.topk) throw WireError("pipeline export: a selection count above top-k");
                const auto put = [&](std::uint32_t v) {
                    for (int i = 0; i < 4; ++i) s.bytes.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
                };
                put(n);
                for (std::uint32_t j = 0; j < n; ++j) put(word(p, std::size_t{r} * g.topk + j));
            }
            b.sections.push_back(std::move(s));
            counts = nullptr;
            break;
        }
        case ExportKind::candidates: {  // one byte per block; a row's blocks past its own count are 0
            const std::uint32_t stride = p.first;
            Section s{SectionKind::candidates, p.layer, stride, R, {}};
            if (stride != 0U) {
                std::vector<bits::Word> words(static_cast<std::size_t>(p.bytes / sizeof(bits::Word)));
                std::memcpy(words.data(), at, static_cast<std::size_t>(p.bytes));
                s.bytes.resize(std::size_t{R} * stride);
                bits::unpack_rows(words.data(), R, stride, [&](std::size_t r) {
                    return bits::blocks((std::uint64_t{layout.position} + r + 1U) / plan.candidate_ratio, g.candidate_block);
                }, s.bytes.data());
            }
            b.sections.push_back(std::move(s));
            break;
        }
        }
    }
    return b;
}

}  // namespace strix::ds41::pipe
