// Pass plan of the routed-expert prompt rows (strix/moe_prompt_pass_plan.hpp): coverage, the rows contract per pass,
// the reserved scratch rows, the 2048-row schedule it replaces, and the tile-batch bound the launches cover.
#include "strix/moe_prompt_pass_plan.hpp"
#include "strix/moe_route_bf16.hpp"
#include "strix/known_prefill_limits.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    namespace pp = strix::moe_prompt_pass;
    expect(pp::rows_for_choice(0U) == 2048U && pp::rows_for_choice(1U) == 4096U && pp::rows_for_choice(2U) == 8192U &&
        pp::rows_for_choice(3U) == 16384U && pp::rows_for_choice(4U) == 32768U, "choices map to 2048 .. 32768");
    expect(pp::rows_for_choice(pp::kDefaultChoice) == 16384U && pp::rows_for_choice(7U) == 16384U,
        "default pass is 16384 rows");
    expect(pp::rows_for_name("") == 16384U && pp::rows_for_name("4096") == 4096U && pp::rows_for_name("32768") == 32768U &&
        pp::rows_for_name("04096") == 16384U && pp::rows_for_name("5000") == 16384U && pp::rows_for_name("x") == 16384U,
        "env spelling: listed choices exactly, anything else the default (envcfg::choice)");

    for (const unsigned pass : pp::kChoices) {
        bool covered = true, contract = true, reserved = true;
        for (unsigned rows = 16U; rows <= strix::known_prefill_max_rows; rows += 8U) {
            const unsigned cap = pp::reserved_rows(rows, pass);
            unsigned sum = 0U, count = 0U;
            for (unsigned r0 = 0U; r0 < rows; ++count) {
                const unsigned n = pp::next_pass(rows - r0, pass);
                if (n < 16U || n % 8U != 0U) contract = false;
                if (n > cap) reserved = false;
                r0 += n;
                sum += n;
            }
            if (sum != rows || count != pp::pass_count(rows, pass)) covered = false;
        }
        expect(covered, "passes cover every row exactly once");
        expect(contract, "every pass has >= 16 rows and a multiple of 8");
        expect(reserved, "every pass fits the reserved scratch rows");
    }

    // The 2048-row schedule this plan replaces: next = left <= 2063 ? left : 2048, reserve = min(2064, rows rounded to 8).
    bool same = true;
    for (unsigned rows = 16U; rows <= 20000U; rows += 8U) {
        if (pp::reserved_rows(rows, 2048U) != std::min(2064U, (rows + 7U) / 8U * 8U)) same = false;
        for (unsigned r0 = 0U; r0 < rows;) {
            const unsigned left = rows - r0, legacy = left <= 2063U ? left : 2048U;
            if (pp::next_pass(left, 2048U) != legacy) same = false;
            r0 += legacy;
        }
    }
    expect(same, "STRIX_MOE_PROMPT_PASS_ROWS=2048 reproduces the previous schedule");

    // Qwen4 MoE geometry (256 experts, top-8): the traced 8K TURBO prompt launched grid Y = 512 per 2048-row pass.
    expect(!pp::wide_tile(2064U, 8U, 256U) && pp::wide_tile(3072U, 8U, 256U) && !pp::wide_tile(3064U, 8U, 256U),
        "128-row tile from 96 assignments per expert (3072 rows at 256 experts, top-8)");
    expect(pp::wide_tile(2048U, 8U, 128U), "128 experts: a 2048-row pass already takes the 128-row tile");
    expect(pp::tile_bound(2048U, 8U, 256U) == 512U, "2048-row pass: 512 batches of 64 rows");
    expect(pp::tile_bound(4096U, 8U, 256U) == 512U, "4096-row pass: 512 batches of 128 rows");
    expect(pp::prompt_tile_bound(8192U, 2048U, 8U, 256U) == 2048U, "8K prompt at 2048: 2048 batches");
    expect(pp::prompt_tile_bound(8192U, 4096U, 8U, 256U) == 1024U, "8K prompt at 4096: 1024 batches");
    expect(pp::prompt_tile_bound(32768U, 4096U, 8U, 256U) * 2U == pp::prompt_tile_bound(32768U, 2048U, 8U, 256U),
        "32K prompt: 4096-row passes halve the tile batches (weight decodes)");
    expect(pp::tile_bound(4096U, 8U, 256U) * 128U == pp::tile_bound(2048U, 8U, 256U) * 64U * 2U,
        "padded-row bound per row unchanged (16 per row)");
    expect(pp::pass_count(8192U, 4096U) == 2U && pp::pass_count(8200U, 4096U) == 2U && pp::pass_count(8216U, 4096U) == 3U,
        "joined tails under 16 rows");
    expect(pp::tile_bound(16U, 8U, 256U) == 128U, "tiny pass: bound by assignments");

    // Longer passes (S1.2): every pass >= 4096 rows is on the 128-row tile, so the pass only changes the weight sweeps.
    expect(pp::wide_tile(16384U, 8U, 256U) && pp::wide_tile(32768U, 8U, 256U), "16K / 32K passes keep the 128-row tile");
    expect(pp::pass_count(8192U, 16384U) == 1U && pp::pass_count(16384U, 16384U) == 1U &&
        pp::pass_count(32768U, 16384U) == 2U && pp::pass_count(32768U, 32768U) == 1U, "sweeps per call at the new passes");
    expect(pp::prompt_tile_bound(8192U, 16384U, 8U, 256U) == 768U && pp::prompt_tile_bound(16384U, 16384U, 8U, 256U) == 1280U &&
        pp::prompt_tile_bound(16384U, 4096U, 8U, 256U) == 2048U, "8K call 1024 -> 768, 16K call 2048 -> 1280 tile batches");
    // The pass never exceeds the call: a short (decode-gap bounded) serving call reserves and runs its own rows.
    expect(pp::reserved_rows(512U, 16384U) == 512U && pp::next_pass(512U, 16384U) == 512U &&
        pp::reserved_rows(16384U, 32768U) == 16384U, "pass follows a shorter call");
    // Reserved rows of every call fit the prefill CSR contract (q51 scratch_layout throws above known_prefill_max_rows).
    bool csr_ok = true;
    for (const unsigned pass : pp::kChoices)
        for (unsigned rows = 16U; rows <= strix::known_prefill_max_rows; rows += 1000U)
            csr_ok = csr_ok && pp::reserved_rows(rows, pass) <= strix::known_prefill_max_rows;
    expect(csr_ok, "reserved pass rows stay within known_prefill_max_rows");
    // Shared envelope layout: the per-row bytes at Qwen4 MoE geometry and the compact slot saving.
    const auto l4 = pp::envelope_layout(4096U, 2048U, 512U, 256U, 8U, false);
    const auto l4c = pp::envelope_layout(4096U, 2048U, 512U, 256U, 8U, true);
    expect(l4.rawdots < l4.csr && l4.csr < l4.bytes && l4.bytes % 256U == 0U, "layout regions in order, 256-byte aligned");
    expect(l4.bytes - l4c.bytes == 4096ULL * 8U * 2048U * 2U, "BF16 slots save rows x top_k x hidden x 2 bytes");
    const auto compact_activation = pp::envelope_layout(4096U, 2048U, 512U, 256U, 8U, false, true);
    constexpr auto activation_values = 4096ULL * 8U * 512U;
    expect(compact_activation.output == l4.output && compact_activation.clear - compact_activation.output == 2U * activation_values &&
        l4.bytes - compact_activation.bytes == 6U * activation_values,
        "compact BF16 activation reserves one packed word per slot and feature");
    const auto s16 = pp::envelope_scratch_bytes(16384U, 16384U, 2048U, 512U, 256U, 8U, false);
    const auto s4 = pp::envelope_scratch_bytes(16384U, 4096U, 2048U, 512U, 256U, 8U, false);
    expect(s16 > 3U * s4 && s16 < 5U * s4 && s16 < (2ULL << 30U), "16K pass scratch ~4x the 4K pass, under 2 GiB at H 2048");
    expect(pp::envelope_scratch_bytes(512U, 16384U, 2048U, 512U, 256U, 8U) ==
        pp::envelope_layout(512U, 2048U, 512U, 256U, 8U).bytes, "a short call is charged its own rows");
    const auto full_bytes = 4096U * strix::moe_route_row_bytes(2048U, 8U, false);
    const auto compact_bytes = 4096U * strix::moe_route_row_bytes(2048U, 8U, true);
    expect(full_bytes == 256U * 1024U * 1024U && compact_bytes == full_bytes / 2U,
        "compact down slots halve the active 4096-row slot image");
    expect(pp::code_tile_rows(4096U, 8U, 256U) == 128U && pp::code_tile_rows(4096U, 10U, 512U) == 128U,
        "full BF16 code passes share a 128-route tile");
    expect(pp::code_tile_rows(4088U, 8U, 256U) == 32U && pp::code_tile_rows(4096U, 4U, 512U) == 32U &&
        pp::code_tile_rows(4096U, 8U, 0U) == 32U, "short or sparse BF16 code passes keep the 32-route tile");

    // Prologue clear rows: K-quant down (Q4_K / Q5_K / Q6_K) and the rot-lut pass run only envelope passes, which never
    // read them; any other down type keeps the full fill (negative controls: Q8_0 8, Q5_1 7, IQ4_NL 20).
    expect(pp::prologue_clear_words(2048U, 12U, false) == 0U && pp::prologue_clear_words(2048U, 13U, false) == 0U &&
        pp::prologue_clear_words(2048U, 14U, false) == 0U, "K-quant down passes skip the unread clear rows");
    expect(pp::prologue_clear_words(2048U, 20U, true) == 0U, "the rot-lut pack pass skips the unread clear rows");
    expect(pp::prologue_clear_words(2048U, 8U, false) == 2048U && pp::prologue_clear_words(2048U, 7U, false) == 2048U &&
        pp::prologue_clear_words(2560U, 20U, false) == 2560U, "other down types keep the full clear");
    expect(std::uint64_t{16384U} * 2048U * 4U == 128ULL << 20U, "a 16384-row pass at H 2048 skips 128 MiB of writes");

    expect(pp::persistent_batch_workers(512U, 12U, 40U) == 4U, "worker count follows device processors");
    expect(pp::persistent_batch_workers(3U, 1U, 40U) == 3U, "short grid keeps the incumbent schedule");
    expect(pp::persistent_batch_workers(512U, 12U, 0U) == 512U, "unknown processor count keeps the schedule");
    for (unsigned n : {1U, 7U, 128U, 512U}) {
        const unsigned workers = pp::persistent_batch_workers(n, 12U, 40U);
        unsigned visits = 0U;
        for (unsigned worker = 0; worker < workers; ++worker)
            for (unsigned batch = worker; batch < n; batch += workers) ++visits;
        expect(visits == n, "workers cover complete and partial groups");
    }

    if (failures != 0) return EXIT_FAILURE;
    std::puts("moe prompt pass plan: PASS");
    return EXIT_SUCCESS;
}
