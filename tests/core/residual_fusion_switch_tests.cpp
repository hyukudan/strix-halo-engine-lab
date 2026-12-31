// CUDA cohort decode residual fusions, host only (nothing runs on a GPU):
//   switch     STRIX_CUDA_DECODE_RESIDUAL_FUSION resolves default OFF; boolean spellings are explicit,
//              invalid values keep the default; admission needs the switch, decode (not prefill) and bound rows.
//   read_norm  bind_residual_read_norm + read_norm_rows_admits: the cohort shapes the engine binds (local site 1 query,
//              full site 3 queries, MoE / output site 1 query; 1..65535 rows; 1..7 previous banks) bind and admit, every
//              row count binds the same per-row geometry (ids do not depend on the live width); what the CUDA body does
//              not reproduce is declined so the caller keeps the separate leaves (an add prologue, an a8g32 image, no
//              normed query, a width above the register readout, rows past the grid, mismatched or overlapping rows).
#include "core/residual_mix.hpp"
#include "exec/cuda_decode_residual_fusion.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace {

namespace mix = strix::core::residual_mix;
namespace fusion = strix::exec::cuda_decode_fusion;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("residual fusion switch: FAIL %s\n", what);
        ++failures;
    }
}

void switch_resolution() {
    check(!fusion::kDefault, "default is off");
    check(!fusion::resolve(nullptr).on && !fusion::resolve(nullptr).from_env, "unset keeps the default");
    check(!fusion::resolve("").on && !fusion::resolve("").from_env, "empty keeps the default");
    check(fusion::resolve("1").on && fusion::resolve("1").from_env, "1 enables");
    check(!fusion::resolve("0").on && fusion::resolve("0").from_env, "0 is an explicit off");
    for (const char* value : {"true", "on", "yes", "ON"})
        check(fusion::resolve(value).on && fusion::resolve(value).from_env, "boolean enables explicitly");
    for (const char* value : {"false", "off", "no", "OFF"})
        check(!fusion::resolve(value).on && fusion::resolve(value).from_env, "boolean disables explicitly");
    for (const char* other : {"2", "10", " 1", "true "})
        check(!fusion::resolve(other).on && !fusion::resolve(other).from_env, "other values keep the default");
    check(fusion::admitted(true, false, true), "decode, bound rows, switch on: admitted");
    check(!fusion::admitted(false, false, true), "switch off: split chain");
    check(!fusion::admitted(true, true, true), "prefill: split chain");
    check(!fusion::admitted(true, false, false), "unbound rows: split chain");
}

// Device-free images: only addresses and sizes are inspected.
struct Rows {
    Rows(unsigned rows, unsigned previous, unsigned queries, unsigned row_width = 2304U)
        : width(row_width), elements(std::size_t{rows} * row_width), banks(previous, std::vector<float>(elements)),
          current(elements), query(std::size_t{queries} * row_width), raw(queries, std::vector<float>(elements)),
          normalized(queries, std::vector<float>(elements)), gain(queries, std::vector<std::uint16_t>(row_width)) {}
    unsigned width;
    std::size_t elements;
    std::vector<std::vector<float>> banks;
    std::vector<float> current, query;
    std::vector<std::vector<float>> raw, normalized;
    std::vector<std::vector<std::uint16_t>> gain;

    bool bind(mix::TransitionArgs& args, unsigned max_rows = mix::kTransitionMaxRows) {
        std::vector<mix::ConstRows> previous;
        for (auto& bank : banks) previous.emplace_back(bank);
        std::vector<mix::MutableRows> r, n;
        std::vector<const std::uint16_t*> g;
        for (std::size_t q = 0; q < raw.size(); ++q) {
            r.emplace_back(raw[q]);
            n.emplace_back(normalized[q]);
            g.push_back(gain[q].data());
        }
        return mix::bind_residual_read_norm(args, previous, current, query, r, n, g, width, 1e-6F, 1e-6F, max_rows);
    }
};

void read_norm_binding() {
    for (const unsigned rows : {1U, 2U, 8U, 64U, 65U})
        for (const unsigned previous : {1U, 3U, 7U})
            for (const unsigned queries : {1U, 3U}) {
                Rows images(rows, previous, queries);
                mix::TransitionArgs args{};
                const bool bound = images.bind(args);
                check(bound, "cohort shape binds");
                check(bound && mix::read_norm_rows_admits(args), "cohort shape admits");
                check(args.mix.rows == rows && args.mix.bank_count == previous + 1U && args.mix.width == 2304U &&
                          args.mix.query_count == queries && mix::norm_count(args) == queries,
                      "per-row geometry");
                check(args.mix.banks[previous] == images.current.data(), "current is the last bank");
                check(!mix::has_prologue(args), "add-free");
                check(args.norm_epsilon == 1e-6F && args.mix.epsilon == 1e-6F, "epsilons");
            }

    // The bound geometry of one row does not depend on how many rows the launch carries.
    {
        Rows one(1U, 3U, 3U), many(64U, 3U, 3U);
        mix::TransitionArgs a{}, b{};
        check(one.bind(a) && many.bind(b), "bind for invariance");
        check(a.mix.width == b.mix.width && a.mix.bank_count == b.mix.bank_count &&
                  a.mix.query_count == b.mix.query_count && a.mix.normalized == b.mix.normalized,
              "row count changes only rows");
    }

    // Declined: the caller runs the separate leaves.
    {
        Rows images(8U, 3U, 1U);
        mix::TransitionArgs args{};
        check(!images.bind(args, 4U), "rows above max_rows do not bind");
    }
    {
        Rows images(1U, 3U, 1U, 4096U + 32U);
        mix::TransitionArgs args{};
        check(!(images.bind(args) && mix::read_norm_rows_admits(args)), "width above 4096 declined");
    }
    {
        Rows images(1U, 0U, 1U);
        mix::TransitionArgs args{};
        check(!images.bind(args), "no previous bank does not bind");
    }
    {
        Rows images(1U, 8U, 1U);
        mix::TransitionArgs args{};
        check(!images.bind(args), "more than kMaxBanks banks does not bind");
    }
    {
        Rows images(2U, 3U, 1U);
        images.normalized[0].resize(images.elements - 1U);
        mix::TransitionArgs args{};
        check(!images.bind(args), "normalized rows of another size do not bind");
    }
    {
        Rows images(1U, 3U, 1U);
        mix::TransitionArgs args{};
        check(images.bind(args), "bind for refusals");
        auto prologue = args;
        std::vector<float> rhs(images.elements);
        prologue.add = {images.banks[0].data(), rhs.data(), images.current.data(), images.elements, false};
        check(!mix::read_norm_rows_admits(prologue), "add prologue declined");
        auto image = args;
        std::vector<std::int8_t> codes(images.elements);
        std::vector<float> deltas(images.elements / 32U);
        image.norm[0].codes = codes.data();
        image.norm[0].deltas = deltas.data();
        check(!mix::read_norm_rows_admits(image), "a8g32 image declined");
        auto bare = args;
        bare.norm[0] = {};
        check(!mix::read_norm_rows_admits(bare), "no normed query declined");
        auto aliased = args;
        aliased.norm[0].output = const_cast<float*>(aliased.mix.banks[0]);
        check(!mix::read_norm_rows_admits(aliased), "normalized output over a bank declined");
        auto same = args;
        same.norm[0].output = same.mix.output[0];
        check(!mix::read_norm_rows_admits(same), "normalized output over the raw row declined");
    }
    {
        // rows = kTransitionMaxRows + 1 never admits (bind clamps to max_rows).
        mix::TransitionArgs args{};
        args.mix.rows = mix::kTransitionMaxRows + 1U;
        check(!mix::read_norm_rows_admits(args), "rows past the grid declined");
    }
}

}  // namespace

int main() {
    switch_resolution();
    read_norm_binding();
    if (failures != 0) {
        std::printf("residual fusion switch: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("residual fusion switch: PASS");
    return 0;
}
