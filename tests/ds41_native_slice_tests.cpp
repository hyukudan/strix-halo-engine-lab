#include "strix/ds41_tier_order.hpp"
#include "deepseek41/serve/ds41_strix.hpp"
#include "strix/ds41_prefill.hpp"
#include <vector>
#include "strix/tier/shadow_probe.hpp"

using strix::deepseek41::NativeExpertSlice;
using strix::serve::Json;

int main() {
    using Probe = strix::tier::ShadowProbePolicy;
    constexpr unsigned probe_ids[]{3, 3, 7, 4, 7, 9};
    constexpr float weights[]{1, 3, 3};
    static_assert(!Probe::confident(probe_ids, weights, 2, 3, 0));
    static_assert(Probe::confident(probe_ids, weights, 2, 3, 2));
    static_assert(!Probe::confident(probe_ids, weights, 2, 3, 4));
    static_assert(Probe::confident(probe_ids, weights, 1, 3, 1));
    static_assert(!Probe::confident(probe_ids, weights, 1, 3, 2));
    static_assert(Probe::tier(0) == 0 && Probe::tier(1) == 0 && Probe::tier(2) == 1 && Probe::tier(3) == 1 && Probe::tier(4) == 2);
    using strix::deepseek41::native_exposed_gbps;
    if (native_exposed_gbps(8000, 2000) != 4.0 || native_exposed_gbps(8000, 0) != 0.0) return 25;
    using strix::deepseek41::native_buffer_slots;
    using strix::deepseek41::native_slot_budget;
    using strix::deepseek41::native_prompt_bank;
    using strix::deepseek41::native_prompt_width;
    static_assert(native_prompt_bank(64) == 32 && native_prompt_bank(81) == 40);
    static_assert(native_prompt_bank(1) == 1);
    using strix::deepseek41::native_prefix_budget;
    using strix::deepseek41::native_prompt_pool;
    constexpr auto repeated = native_prompt_pool({5400, 80}, 1, false, true);
    static_assert(repeated.residents == 5400 && repeated.prompt_experts == 80);
    constexpr auto wide = native_prompt_pool({5400, 80}, 1, false);
    static_assert(wide.residents + wide.prompt_experts == 5480 && wide.prompt_experts == 256);
    static_assert(native_prompt_pool({5400, 80}, 2, false).residents == 5400);
    static_assert(native_prompt_pool({5400, 80}, 1, true).residents == 5400);
    static_assert(native_prompt_pool({4096, 80}, 1, false).residents == 4096);
    static_assert(native_prefix_budget(256, 8192, 384) == 128);
    static_assert(native_prefix_budget(256, 2328, 384) == 37);
    static_assert(native_prefix_budget(256, 1, 384) == 1);
    static_assert(native_prefix_budget(80, 1, 192) == 40);
    constexpr auto off = native_slot_budget(5221, 37, false, 240);
    constexpr auto on = native_slot_budget(5221, 37, true, 240);
    static_assert(off.residents == on.residents && on.residents == 5184);
    static_assert(off.prompt_experts == 0 && on.prompt_experts == 240);
    static_assert(native_slot_budget(5296, 48, true, 80).residents * 2 == 10496);
    static_assert(native_slot_budget(5296, 48, true, 27).prompt_experts == 27);
    static_assert(strix::deepseek41::uma_floor == 11776ULL << 20);
    using strix::deepseek41::native_residual_end;
    static_assert(native_residual_end(0, 7, 4, 2) == 4);
    static_assert(native_residual_end(3, 10, 4, 4) == 7);
    static_assert(native_residual_end(5, 10, 4, 4) == 5);
    static_assert(native_residual_end(5, 10, 4, 6) == 10);
    static_assert(native_residual_end(8, 8, 4, 0) == 4);
    constexpr auto test_stride = 16ULL << 20;
    static_assert(native_buffer_slots(1, test_stride, 5, 8) == 37);
    static_assert(native_buffer_slots(2, test_stride, 5, 8) == 38);
    static_assert(native_buffer_slots(1, test_stride, 0, 0) == 32);
    constexpr std::int64_t bytes = 18800640;
    for (unsigned world : {1U, 2U}) {
        const unsigned width = 384 / world;
        const std::uint32_t seed[]{width - 1, width - 1, 0};
        const auto order = strix::ds41::native_tier_order(seed, width, 2000, 2000);
        if (order.front() != width - 1 || order.size() != width * 40) return 20;
        std::vector<bool> seen(order.size());
        for (auto key : order) {
            if (key >= seen.size() || seen[key]) return 21;
            seen[key] = true;
        }
        if (order[1] != 0) return 26;
        const auto fallback = strix::ds41::native_tier_order({}, width, 2000, 2000);
        for (unsigned start : {0U, 2000U}) {
            unsigned counts[40]{};
            for (unsigned i = start; i < start + 2000; ++i) ++counts[fallback[i] / width];
            if (!(counts[0] > counts[14] && counts[14] > counts[15] && counts[39] > counts[15])) return 22;
        }
        for (unsigned rank = 0; rank < world; ++rank) {
            const NativeExpertSlice slice{world, rank, rank * 192, 384 / world};
            slice.validate();
            strix::deepseek41::NativeRouteHistory history;
            for (auto& row : history.rows) {
                row.ids[0] = width - 1;
                row.count = 1;
            }
            unsigned calls = 0;
            for (unsigned layer = 0; layer < 40; ++layer) {
                unsigned expected = layer + 1;
                history.suggest(layer, [&](unsigned next, const auto& row) {
                    if (next != expected++ || row.ids[0] >= slice.count) throw std::logic_error("bad local hint");
                    ++calls;
                });
            }
            if (calls != 77) return 23;
            history.rows[39].count = 0;
            history.suggest(38, [&](unsigned, const auto&) { ++calls; });
            if (calls != 77) return 24;
            Json descriptor = Json::object(), config = Json::object(), files = Json::array();
            if (slice.lookahead(descriptor).min_rows != 0) return 7;
            config.set("min_rows", 3);
            for (unsigned r = 0; r < world; ++r) files.push(std::to_string(r));
            config.set("priors", files);
            descriptor.set("x-lookahead", config);
            const auto lookahead = slice.lookahead(descriptor);
            if (lookahead.min_rows != 3 || lookahead.prior != std::to_string(rank)) return 8;
            config.set("min_rows", 2);
            descriptor.set("x-lookahead", config);
            try {
                (void)slice.lookahead(descriptor);
                return 9;
            } catch (const std::invalid_argument&) {}
            // Interleave both halves so each row contributes three slots to each rank.
            std::vector<std::uint32_t> ids(384);
            for (unsigned i = 0; i < 192; ++i) {
                ids[2 * i] = i + 192;
                ids[2 * i + 1] = i;
            }
            // Repeated routes on both sides of the peer/own boundary, partial
            // last lease, and a rank with no local requests.
            for (unsigned n : {1U, 8192U}) for (unsigned staged : {0U, 93U}) {
                std::vector<unsigned> prompt(n * 6), visits(prompt.size()), loads(384);
                for (unsigned i = 0; i < prompt.size(); ++i) prompt[i] = n == 1 ? i : ids[i % ids.size()];
                unsigned reductions = 0, expected = native_prompt_bank(80);
                strix::deepseek41::native_prompt_groups(prompt, 384, slice.first, slice.count, native_prompt_bank(80), staged,
                    [&](auto group, const auto& masked, auto remaining, bool ready) {
                        if (group.size() > (ready ? staged : expected) || reductions) throw std::logic_error("lease");
                        for (auto id : group) ++loads.at(id);
                        for (unsigned i = 0; i < masked.size(); ++i) {
                            if (masked[i] == 384) continue;
                            if (masked[i] != prompt[i] || !std::binary_search(group.begin(), group.end(), masked[i]))
                                throw std::logic_error("slot");
                            ++visits[i];
                        }
                        reductions += remaining.empty();
                        const auto hit = [](unsigned id) { return id % 3U == 0; };
                        expected = native_prompt_width(remaining, native_prompt_bank(80), hit);
                        const auto batch = remaining.first(expected);
                        const auto cold = std::count_if(batch.begin(), batch.end(), [&](auto id) { return !hit(id); });
                        if (cold > 40 || (expected < remaining.size() && (cold != 40 || hit(remaining[expected]))))
                            throw std::logic_error("bank capacity");
                        return expected;
                    });
                if (reductions != 1) return 26;
                for (unsigned i = 0; i < prompt.size(); ++i) {
                    const unsigned owned = prompt[i] >= slice.first && prompt[i] < slice.first + slice.count;
                    if (loads[prompt[i]] != owned || visits[i] != owned) return 27;
                }
            }
            const auto routes = strix::ds41::build_prefill_expert_assignments(
                ids, 64, 6, 384, 192, 16, slice.first, slice.first + slice.count);
            if (routes.batch_expert.size() != slice.count || routes.entry_slots.size() != slice.count) return 5;
            for (unsigned i = 0; i < slice.count; ++i)
                if (routes.batch_expert[i] != i || ids.at(routes.entry_slots[i]) != slice.first + i) return 6;
            for (const auto stride : {bytes, bytes + 4096}) {
                Json part = Json::object(), parts = Json::array(), bank = Json::object(), benefit = Json::array();
                constexpr std::int64_t offset = 123456789012;
                part.set("offset", offset);
                part.set("bytes", bytes);
                part.set("source", 7);
                if (stride != bytes) part.set("stride", stride);
                parts.push(part);
                bank.set("parts", parts);
                bank.set("n_units", 384);
                for (int i = 0; i < 384; ++i) benefit.push(i);
                bank.set("benefit", benefit);
                const auto original = bank.dump();
                slice.slice_layer(bank);
                if (world == 1 && bank.dump() != original) return 1;
                const auto& local = bank.find("parts")->as_array().front();
                if (local.find("source")->as_int() != 7 || bank.find("n_units")->as_int() != slice.count) return 2;
                for (unsigned i = 0; i < slice.count; ++i) {
                    const unsigned global = rank * 192 + i;
                    if (local.find("offset")->as_int() + i * stride != offset + global * stride ||
                        bank.find("benefit")->as_array().at(i).as_int() != global) return 3;
                }
            }
        }
    }
    try {
        NativeExpertSlice{2, 1, 0, 192}.validate();
        return 4;
    } catch (const std::invalid_argument&) {}
}
