// CPU test of the FRONT's packed boundary export (strix/ds41_pipeline_export.hpp): against a stand-in for the device
// state, the boundary built from ONE packed buffer (one copy per piece, a single wait) encodes to the same STEP
// message, byte for byte, as the boundary read piece by piece (the form before), for every cut and in detail for cut
// 20 and cut 23; the pieces never overlap; the buffer is reused dirty across steps; the boundary owns its bytes.
#include "strix/deepseek41_model.hpp"
#include "strix/ds41_pipeline_export.hpp"
#include "strix/ds41_pipeline_wire.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
#include "deepseek41_real_config.inc"

namespace pipe = strix::ds41::pipe;
namespace bits = strix::attn::candidate_bits;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

// The state a FRONT's device holds after a step of `rows` rows at `position`: what export_boundary reads.
struct FakeDevice {
    std::uint32_t position = 0, rows = 0;
    std::vector<std::uint32_t> tokens;
    std::vector<float> stream;
    std::vector<float> mix;
    std::map<std::uint32_t, std::vector<std::uint8_t>> kv, idx_keys;      // whole caches, by source layer
    std::map<std::uint32_t, std::vector<std::uint32_t>> counts, ids;      // rows, rows x topk
    std::vector<bits::Word> candidates;                                  // rows x words(stride)
};

FakeDevice make_device(const pipe::BoundaryPlan& plan, const pipe::BoundaryGeometry& g, std::uint32_t position, std::uint32_t rows, std::mt19937& rng) {
    FakeDevice d;
    d.position = position;
    d.rows = rows;
    std::uniform_real_distribution<float> real(-4.0F, 4.0F);
    std::uniform_int_distribution<std::uint32_t> any;
    for (std::uint32_t r = 0; r < rows; ++r) d.tokens.push_back(any(rng) % g.vocab);
    d.stream.resize(std::size_t{rows} * g.hc * g.hidden);
    for (auto& v : d.stream) v = real(rng);
    d.mix.resize(std::size_t{rows} * g.mix_floats());
    for (auto& v : d.mix) v = real(rng);
    for (const auto& s : plan.kv_sources) {
        const std::size_t entries = (position + rows) / s.ratio + 1U;
        auto& kv = d.kv[s.layer];
        auto& ix = d.idx_keys[s.layer];
        kv.resize(entries * g.kv_entry_bytes);
        ix.resize(entries * g.idx_entry_bytes);
        for (auto& v : kv) v = static_cast<std::uint8_t>(any(rng));
        for (auto& v : ix) v = static_cast<std::uint8_t>(any(rng));
    }
    for (const auto& s : plan.topk_sources) {
        auto& counts = d.counts[s.layer];
        auto& ids = d.ids[s.layer];
        ids.resize(std::size_t{rows} * g.topk);
        for (auto& v : ids) v = any(rng);  // the ids past a row's count are stale device memory: never sent
        for (std::uint32_t r = 0; r < rows; ++r) {
            const std::uint32_t count = (position + r + 1U) / s.ratio;
            counts.push_back(std::min(count, g.topk));
        }
    }
    if (plan.candidate_source >= 0) {
        const std::uint32_t count = (position + rows) / plan.candidate_ratio;
        const std::uint32_t stride = (count + g.candidate_block - 1U) / g.candidate_block;
        d.candidates.resize(std::size_t{rows} * bits::words(stride));
        for (auto& v : d.candidates) v = any(rng);  // stale bits above a row's own blocks included
    }
    return d;
}

// The boundary read piece by piece (one synchronous copy per piece: the export before the packed buffer).
pipe::Boundary reference_boundary(const FakeDevice& d, const pipe::BoundaryPlan& plan, const pipe::BoundaryGeometry& g) {
    const std::uint32_t R = d.rows, p = d.position;
    pipe::Boundary b;
    b.position = p;
    b.rows = R;
    b.tokens = d.tokens;
    b.stream = d.stream;
    pipe::Section mix{pipe::SectionKind::mix_ffn, plan.cut - 1U, 0U, R, {}};
    mix.bytes.resize(d.mix.size() * 4U);
    std::memcpy(mix.bytes.data(), d.mix.data(), mix.bytes.size());
    b.sections.push_back(std::move(mix));
    for (const auto& src : plan.kv_sources) {
        const std::uint32_t first = p / src.ratio, n = (p + R) / src.ratio - first;
        pipe::Section k{pipe::SectionKind::kv_entries, src.layer, first, n, {}};
        const auto& kv = d.kv.at(src.layer);
        const auto& ix = d.idx_keys.at(src.layer);
        k.bytes.assign(kv.begin() + std::ptrdiff_t(first) * g.kv_entry_bytes, kv.begin() + std::ptrdiff_t(first + n) * g.kv_entry_bytes);
        k.bytes.insert(k.bytes.end(), ix.begin() + std::ptrdiff_t(first) * g.idx_entry_bytes, ix.begin() + std::ptrdiff_t(first + n) * g.idx_entry_bytes);
        b.sections.push_back(std::move(k));
    }
    for (const auto& src : plan.topk_sources) {
        pipe::Section k{pipe::SectionKind::topk, src.layer, 0U, R, {}};
        const auto put = [&](std::uint32_t v) {
            for (int i = 0; i < 4; ++i) k.bytes.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
        };
        for (std::uint32_t r = 0; r < R; ++r) {
            const std::uint32_t count = d.counts.at(src.layer)[r];
            put(count);
            for (std::uint32_t j = 0; j < count; ++j) put(d.ids.at(src.layer)[std::size_t{r} * g.topk + j]);
        }
        b.sections.push_back(std::move(k));
    }
    if (plan.candidate_source >= 0) {
        const std::uint32_t count = (p + R) / plan.candidate_ratio;
        const std::uint32_t stride = (count + g.candidate_block - 1U) / g.candidate_block;
        pipe::Section k{pipe::SectionKind::candidates, static_cast<std::uint32_t>(plan.candidate_source), stride, R, {}};
        k.bytes.resize(std::size_t{R} * stride);
        const std::size_t row_words = static_cast<std::size_t>(bits::words(stride));
        for (std::uint32_t r = 0; r < R; ++r) {
            const std::uint64_t own = bits::blocks((std::uint64_t{p} + r + 1U) / plan.candidate_ratio, g.candidate_block);
            for (std::uint32_t blk = 0; blk < stride; ++blk)
                k.bytes[std::size_t{r} * stride + blk] = blk < own && bits::test(d.candidates.data() + r * row_words, blk) ? 1U : 0U;
        }
        b.sections.push_back(std::move(k));
    }
    return b;
}

struct Packed {
    std::vector<std::uint8_t> buffer;  // the reusable staging buffer: never cleared between steps
    std::size_t copies = 0, waits = 0;
};

// The packed export: one copy per piece into the buffer, ONE wait, then unpack.
pipe::Boundary packed_boundary(const FakeDevice& d, const pipe::BoundaryPlan& plan, const pipe::BoundaryGeometry& g, Packed& staging) {
    const auto layout = pipe::export_layout(plan, g, d.position, d.rows);
    if (staging.buffer.size() < layout.bytes) staging.buffer.resize(static_cast<std::size_t>(layout.bytes), 0xCDU);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    for (const auto& piece : layout.pieces) {
        expect(piece.offset % 8U == 0U && piece.offset + piece.bytes <= layout.bytes, "piece inside the layout, aligned");
        spans.push_back({piece.offset, piece.offset + piece.bytes});
        if (piece.bytes == 0U) continue;
        const void* src = nullptr;
        switch (piece.kind) {
        case pipe::ExportKind::stream: src = d.stream.data(); break;
        case pipe::ExportKind::mix: src = d.mix.data(); break;
        case pipe::ExportKind::kv: src = d.kv.at(piece.layer).data() + std::size_t{piece.first} * g.kv_entry_bytes; break;
        case pipe::ExportKind::idx_keys: src = d.idx_keys.at(piece.layer).data() + std::size_t{piece.first} * g.idx_entry_bytes; break;
        case pipe::ExportKind::topk_counts: src = d.counts.at(piece.layer).data(); break;
        case pipe::ExportKind::topk_ids: src = d.ids.at(piece.layer).data(); break;
        case pipe::ExportKind::candidates: src = d.candidates.data(); break;
        }
        std::memcpy(staging.buffer.data() + piece.offset, src, static_cast<std::size_t>(piece.bytes));
        ++staging.copies;
    }
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 1; i < spans.size(); ++i) expect(spans[i - 1U].second <= spans[i].first, "pieces do not overlap");
    ++staging.waits;  // the single completion wait of the step
    return pipe::unpack_export(layout, plan, g, d.tokens, {staging.buffer.data(), static_cast<std::size_t>(layout.bytes)});
}

void compare(const pipe::BoundaryPlan& plan, const pipe::BoundaryGeometry& g, std::uint32_t position, std::uint32_t rows, std::mt19937& rng, Packed& staging) {
    const std::string at = "cut " + std::to_string(plan.cut) + " position " + std::to_string(position) + " rows " + std::to_string(rows);
    const auto device = make_device(plan, g, position, rows, rng);
    const auto want = reference_boundary(device, plan, g);
    const std::size_t copies_before = staging.copies, waits_before = staging.waits;
    auto got = packed_boundary(device, plan, g, staging);
    try {
        pipe::validate_boundary(got, plan, g);
    } catch (const std::exception& e) {
        expect(false, at + ": packed boundary refused: " + e.what());
    }
    const auto wire_want = pipe::encode(pipe::StepMsg{0U, want});
    const auto wire_got = pipe::encode(pipe::StepMsg{0U, got});
    expect(wire_got == wire_want, at + ": the STEP message is the same bytes");
    expect(staging.waits == waits_before + 1U, at + ": one wait");
    const auto layout = pipe::export_layout(plan, g, position, rows);
    expect(layout.pieces.size() == 2U + 2U * plan.kv_sources.size() + 2U * plan.topk_sources.size() + (plan.candidate_source >= 0 ? 1U : 0U), at + ": pieces of the cut");
    expect(staging.copies - copies_before <= layout.pieces.size(), at + ": at most one copy per piece");
    const auto wire = pipe::step_bytes(plan, g, position, rows);
    expect(wire_got.size() + pipe::kHeaderBytes <= wire.total(), at + ": inside step_bytes (the planner's seam)");
    // ownership: the boundary keeps its bytes when the buffer is reused
    std::fill(staging.buffer.begin(), staging.buffer.end(), std::uint8_t{0x5A});
    expect(pipe::encode(pipe::StepMsg{0U, got}) == wire_want, at + ": the boundary owns its bytes");
}
}  // namespace

int main() {
    const auto config = strix::deepseek41::parse_config_json(real_config_json);
    const auto attrs = strix::deepseek41::layer_attributes(config);
    const auto g = pipe::boundary_geometry(config);
    std::mt19937 rng(20261214U);
    Packed staging;
    // cut 20 (rows only) and cut 23 (KV, selection and candidates of layer 20): positions on both sides of the top-k
    // bound and of a candidate word, row counts 1 .. 16
    for (const std::uint32_t cut : {20U, 23U}) {
        const auto plan = pipe::plan_boundary(attrs, cut);
        expect(cut == 20U ? plan.kv_sources.empty() && plan.topk_sources.empty() && plan.candidate_source < 0
                          : plan.kv_sources.size() == 1U && plan.topk_sources.size() == 1U && plan.candidate_source == 20,
               "cut " + std::to_string(cut) + ": its sections");
        for (const std::uint32_t rows : {1U, 2U, 5U, 8U, 16U})
            for (const std::uint32_t position : {0U, 1U, 250U, 255U, 256U, 509U, 511U, 512U, 2047U, 8191U, 65533U})
                compare(plan, g, position, rows, rng, staging);
    }
    {
        const auto layout20 = pipe::export_layout(pipe::plan_boundary(attrs, 20U), g, 8191U, 1U);
        const auto layout23 = pipe::export_layout(pipe::plan_boundary(attrs, 23U), g, 8191U, 1U);
        expect(layout20.pieces.size() == 2U && layout23.pieces.size() == 7U, "cut 20: 2 copies; cut 23: 7 copies; one wait each (it was one wait per copy)");
        expect(layout20.bytes == 81920U + 96U, "cut 20: the stream and the mix");
        expect(layout23.bytes == 81920U + 96U + 288U + 72U + 8U + 2048U + 128U, "cut 23: + KV entry, index key, count, 512 ids, 1024 candidate bits");
    }
    // every cut, ratio-2 parity included (odd positions complete no entry or one)
    for (std::uint32_t cut = 1; cut < g.layers; ++cut) {
        const auto plan = pipe::plan_boundary(attrs, cut);
        for (const std::uint32_t rows : {1U, 3U, 8U})
            for (const std::uint32_t position : {0U, 7U, 300U, 4096U}) compare(plan, g, position, rows, rng, staging);
    }
    if (failures != 0) {
        std::fprintf(stderr, "ds41 pipeline export tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("ds41 pipeline export tests pass (%zu steps, %zu copies, %zu waits)\n", staging.waits, staging.copies, staging.waits);
    return 0;
}
