// Shared Engram row preparation contract (include/strix/engram/row_prep.hpp): host reference of both forms.
//   decode        == engram::decode_row (spec.cpp) for every RowScale, all 256 codes;
//   decode_bf16   == decode followed by a round_to_bf16 pass over the output (the two launches it replaces), for every
//                    RowScale, and == ds41::engram_rows_to_bf16 on every (E4M3 code, E8M0 scale) pair: all 65,536,
//                    NaN codes, zeros of both signs, underflowing and overflowing scales included;
//   head_rms_bf16 == the model-B oracle row statements (src/modelb/ref/modelb_host_ref.cpp Impl::engram: x = bf(e4m3),
//                    rms_norm with ds41::chunked_dot, eps 2^-7), transcribed here with the non-template chunked_dot.
#include "strix/ds41_layer.hpp"
#include "strix/ds41_scalar_codecs.hpp"
#include "strix/engram/row_prep.hpp"
#include "strix/engram/spec.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}
std::uint32_t bits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}
struct Lcg {
    std::uint64_t s;
    std::uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 33U);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFU) / 16777216.0F; }
};

// Rows whose codes walk all 256 values (NaN codes 0x7f / 0xff excluded unless `nan`).
std::vector<std::uint8_t> make_rows(const strix::engram::RowFormat& f, std::uint32_t count, Lcg& g, bool nan) {
    std::vector<std::uint8_t> rows(static_cast<std::size_t>(count) * f.bytes());
    for (std::uint32_t i = 0; i < count; ++i) {
        std::uint8_t* r = rows.data() + static_cast<std::size_t>(i) * f.bytes();
        if (f.scale == strix::engram::RowScale::bf16) {
            for (std::uint32_t j = 0; j < f.elements; ++j) {
                const float v = g.uniform(-2.0F, 2.0F);
                const std::uint16_t b = strix::weight::scalar_float::bf16_encode(v);
                r[2U * j] = static_cast<std::uint8_t>(b & 0xFFU);
                r[2U * j + 1U] = static_cast<std::uint8_t>(b >> 8U);
            }
            continue;
        }
        if (f.scale == strix::engram::RowScale::i8_bf16_per_row) {
            for (std::uint32_t j = 0; j < f.elements; ++j) {
                const int q = static_cast<int>((g.next() % 255U)) - 127;
                r[j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
            const std::uint16_t s = strix::weight::scalar_float::bf16_encode(g.uniform(0.002F, 0.25F));
            r[f.elements] = static_cast<std::uint8_t>(s & 0xFFU);
            r[f.elements + 1U] = static_cast<std::uint8_t>(s >> 8U);
            continue;
        }
        for (std::uint32_t j = 0; j < f.elements; ++j) {
            auto c = static_cast<std::uint8_t>((i * 37U + j * 11U + (g.next() & 3U)) & 0xFFU);
            if (!nan && (c & 0x7FU) == 0x7FU) c = static_cast<std::uint8_t>(c ^ 1U);
            r[j] = c;
        }
        if (f.scale == strix::engram::RowScale::e8m0_per32)
            for (std::uint32_t b = 0; b < f.elements / 32U; ++b) r[f.elements + b] = static_cast<std::uint8_t>(110U + (g.next() % 30U));
        if (f.scale == strix::engram::RowScale::f32_per_row) {
            const float s = g.uniform(0.001F, 2.0F);
            std::memcpy(r + f.elements, &s, sizeof s);
        }
    }
    return rows;
}

void decode_case(strix::engram::RowScale scale, std::uint32_t elements) {
    using namespace strix::engram;
    Lcg g{elements * 7U + static_cast<std::uint32_t>(scale)};
    const RowFormat f{elements, scale};
    const std::uint32_t count = 40;
    const auto rows = make_rows(f, count, g, false);
    std::vector<float> out(static_cast<std::size_t>(count) * elements), want(elements);
    RowPrepView v;
    v.form = RowPrepForm::decode;
    v.fmt = f;
    v.rows = rows.data();
    v.row_count = count;
    v.out = out.data();
    row_prep_reference(v);
    bool same = true;
    for (std::uint32_t i = 0; i < count; ++i) {
        decode_row(f, std::span<const std::uint8_t>(rows.data() + static_cast<std::size_t>(i) * f.bytes(), f.bytes()), want);
        for (std::uint32_t j = 0; j < elements; ++j) same = same && bits(out[static_cast<std::size_t>(i) * elements + j]) == bits(want[j]);
    }
    check(same, "decode form == engram::decode_row (bitwise)");
}

// decode_bf16 against the two passes it replaces: the decode form, then round_to_bf16 over the stored FP32.
std::uint64_t bf16_mismatches(const strix::engram::RowFormat& f, const std::vector<std::uint8_t>& rows, std::uint32_t count) {
    using namespace strix::engram;
    const std::size_t n = static_cast<std::size_t>(count) * f.elements;
    std::vector<float> two(n), one(n);
    RowPrepView v;
    v.fmt = f;
    v.rows = rows.data();
    v.row_count = count;
    v.form = RowPrepForm::decode;
    v.out = two.data();
    row_prep_reference(v);
    for (auto& x : two) x = strix::numeric::round_to_bf16(x);
    v.form = RowPrepForm::decode_bf16;
    v.out = one.data();
    row_prep_reference(v);
    std::uint64_t bad = 0;
    for (std::size_t i = 0; i < n; ++i) bad += bits(one[i]) != bits(two[i]);
    return bad;
}

void decode_bf16_case(strix::engram::RowScale scale, std::uint32_t elements) {
    Lcg g{elements * 13U + static_cast<std::uint32_t>(scale)};
    const strix::engram::RowFormat f{elements, scale};
    const auto rows = make_rows(f, 40U, g, true);  // NaN codes included
    check(bf16_mismatches(f, rows, 40U) == 0U, "decode_bf16 == round_to_bf16 over decode (bitwise)");
}

// DS41's rows: row s holds the 256 codes in order under the scale code s in each of its 8 blocks, so the 256 rows hold
// every (code, scale) pair. Also the model's own CPU reference of the row preparation.
void decode_bf16_ds41_exhaustive() {
    using namespace strix::engram;
    const RowFormat f{256U, RowScale::e8m0_per32};
    std::vector<std::uint8_t> rows(256U * static_cast<std::size_t>(f.bytes()));
    for (std::uint32_t s = 0; s < 256U; ++s) {
        std::uint8_t* r = rows.data() + static_cast<std::size_t>(s) * f.bytes();
        for (std::uint32_t j = 0; j < 256U; ++j) r[j] = static_cast<std::uint8_t>((j * 37U + s) & 0xFFU);  // 37 is odd: a permutation
        for (std::uint32_t b = 0; b < 8U; ++b) r[256U + b] = static_cast<std::uint8_t>(s);
    }
    check(bf16_mismatches(f, rows, 256U) == 0U, "decode_bf16 == round_to_bf16 over decode on all 65,536 (code, scale) pairs");
    std::vector<float> one(256U * 256U), model(256U * 256U);
    RowPrepView v;
    v.form = RowPrepForm::decode_bf16;
    v.fmt = f;
    v.rows = rows.data();
    v.row_count = 256U;
    v.out = one.data();
    row_prep_reference(v);
    strix::ds41::engram_rows_to_bf16(rows, model);
    std::uint64_t bad = 0, nan = 0, zero = 0, inf = 0, changed = 0;
    std::vector<float> plain(256U * 256U);
    v.form = RowPrepForm::decode;
    v.out = plain.data();
    row_prep_reference(v);
    for (std::size_t i = 0; i < one.size(); ++i) {
        bad += bits(one[i]) != bits(model[i]);
        nan += one[i] != one[i];
        zero += (bits(one[i]) & 0x7FFFFFFFU) == 0U;
        inf += (bits(one[i]) & 0x7FFFFFFFU) == 0x7F800000U;
        changed += bits(one[i]) != bits(plain[i]);
        if (one[i] == one[i]) check((bits(one[i]) & 0xFFFFU) == 0U, "a rounded value has a BF16 payload");
    }
    check(bad == 0U, "decode_bf16 == ds41::engram_rows_to_bf16 on all 65,536 (code, scale) pairs");
    // the set is not trivial: NaN codes, zeros and overflowed products are in it
    check(nan >= 2U * 256U && zero >= 2U * 256U, "the exhaustive rows hold NaN codes and zeros");
    std::printf("decode_bf16 ds41 exhaustive: 65536 pairs, %llu NaN, %llu zero, %llu infinite, %llu changed by the rounding\n",
                static_cast<unsigned long long>(nan), static_cast<unsigned long long>(zero), static_cast<unsigned long long>(inf),
                static_cast<unsigned long long>(changed));
}

// The oracle's statements (modelb_host_ref.cpp: bf, rms_norm with dot = ds41 chunked dot, eps), for one row.
void oracle_row(const std::uint8_t* codes, std::uint32_t n, const float* w, float eps, float* y) {
    std::vector<float> row(n);
    for (std::uint32_t j = 0; j < n; ++j) row[j] = strix::ds41::round_to_bf16(strix::ds41::codec::e4m3(codes[j]));
    const float r = 1.0F / strix::ds41::declared_sqrt(strix::ds41::chunked_dot(row.data(), row.data(), n) / static_cast<float>(n) + eps);
    for (std::uint32_t j = 0; j < n; ++j) y[j] = strix::ds41::round_to_bf16(w[j] * strix::ds41::round_to_bf16(row[j] * r));
}

void head_rms_case(std::uint32_t elements, std::uint32_t heads, std::uint32_t tokens, bool zero_row) {
    using namespace strix::engram;
    Lcg g{elements * 131U + heads};
    const RowFormat f{elements, RowScale::none};
    const std::uint32_t count = tokens * heads;
    auto rows = make_rows(f, count, g, false);
    if (zero_row) std::memset(rows.data(), 0, f.bytes());  // all-zero codes: r = 1 / sqrt(eps), output +-0
    std::vector<float> w(static_cast<std::size_t>(heads) * elements);
    for (auto& x : w) x = strix::ds41::round_to_bf16(g.uniform(-2.0F, 2.0F));
    std::vector<float> out(static_cast<std::size_t>(count) * elements), want(elements);
    RowPrepView v;
    v.form = RowPrepForm::head_rms_bf16;
    v.fmt = f;
    v.rows = rows.data();
    v.row_count = count;
    v.out = out.data();
    v.norm_weight = w.data();
    v.heads = heads;
    v.eps = 0.0078125F;
    row_prep_reference(v);
    bool same = true, bf16 = true;
    for (std::uint32_t i = 0; i < count; ++i) {
        oracle_row(rows.data() + static_cast<std::size_t>(i) * f.bytes(), elements, w.data() + static_cast<std::size_t>(i % heads) * elements,
                   v.eps, want.data());
        for (std::uint32_t j = 0; j < elements; ++j) {
            const float o = out[static_cast<std::size_t>(i) * elements + j];
            same = same && bits(o) == bits(want[j]);
            bf16 = bf16 && (bits(o) & 0xFFFFU) == 0U;
        }
    }
    check(same, "head_rms_bf16 == oracle row statements (bitwise)");
    check(bf16, "head_rms_bf16 outputs are BF16 values");
}

void validation() {
    using namespace strix::engram;
    RowPrepView v;
    v.form = RowPrepForm::head_rms_bf16;
    v.fmt = RowFormat{96U, RowScale::none};
    v.heads = 16U;
    v.row_count = 32U;
    check(row_prep_invalid(v) == nullptr, "model-B view (96 x 16 heads) is supported");
    v.row_count = 33U;
    check(row_prep_invalid(v) != nullptr, "partial token rejected");
    v.row_count = 32U;
    v.fmt.elements = 704U;
    check(row_prep_invalid(v) != nullptr, "more than one lane-dot chunk rejected");
    v.fmt = RowFormat{96U, RowScale::none};
    v.heads = 0U;
    check(row_prep_invalid(v) != nullptr, "heads 0 rejected");
    v.form = RowPrepForm::decode;
    v.fmt = RowFormat{48U, RowScale::e8m0_per32};
    check(row_prep_invalid(v) != nullptr, "e8m0_per32 with a partial block rejected");
    bool threw = false;
    try {
        row_prep_reference(v);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "reference throws on an unsupported view");
}

}  // namespace

int main() {
    using strix::engram::RowScale;
    decode_case(RowScale::e8m0_per32, 256U);  // DS41 rows (264 B)
    decode_case(RowScale::none, 96U);         // model-B rows (96 B)
    decode_case(RowScale::f32_per_row, 64U);
    decode_case(RowScale::bf16, 96U);         // HF Hy4.1 BF16 rows (192 B)
    decode_case(RowScale::i8_bf16_per_row, 96U);  // opt-in FAST 98 B cache rows (96xINT8 + BF16 scale)
    decode_bf16_case(RowScale::e8m0_per32, 256U);
    decode_bf16_case(RowScale::none, 96U);
    decode_bf16_case(RowScale::f32_per_row, 64U);  // the one scale whose products need the rounding
    decode_bf16_case(RowScale::bf16, 96U);
    decode_bf16_case(RowScale::i8_bf16_per_row, 96U);
    decode_bf16_ds41_exhaustive();
    head_rms_case(96U, 16U, 9U, false);  // model-B geometry
    head_rms_case(96U, 16U, 2U, true);
    head_rms_case(40U, 3U, 5U, false);   // a row width that is not a multiple of the wave
    validation();
    if (failures) return 1;
    std::printf("PASS engram row prep (decode == decode_row, decode_bf16 == decode + round, head_rms_bf16 == oracle statements)\n");
    return 0;
}
