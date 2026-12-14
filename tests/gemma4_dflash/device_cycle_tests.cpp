#define fixture draft_fixture
#include "fixture.hpp"
#undef fixture
#include "../gemma4_gpu/fixture.hpp"
#include "gemma4/dflash/device.hpp"
#include "gemma4/kernels/device.hpp"
#include "gemma4/prefill/device.hpp"

namespace g4 = strix::gemma4;
namespace df = g4::dflash;

namespace {
void resident_prompt() {
    namespace pf = g4::prefill;
    namespace sp = strix::spec;
    const auto model = fixture::tiny(6);
    const auto weights = g4::bind_host_weights(model);
    fixture::Tables tables;
    g4::gpu::DeviceTarget target(weights, tables.view());
    pf::DevicePrefill eager(weights, tables.view(), pf::Residency::host, false, pf::AttentionMode::canonical);
    pf::DevicePrefill borrowed(target, pf::AttentionMode::canonical, pf::Linears::wmma, pf::LowBit::off, false);
    refuses([&] { (void)borrowed.last_logits(); });

    auto shape = draft_fixture::shape();
    shape.hidden = weights.config.hidden;
    draft_fixture::Tables rope(1024, shape.head_dim);
    auto draft = std::make_shared<df::DraftModel>(draft_fixture::weights(shape), rope.view(),
                                                  target.resident_embedding(), target.resident_head());
    df::DeviceDrafter host(draft), direct(draft);
    g4::gpu::DeviceStream plain(weights.config, 1024), resident(weights.config, 1024);
    std::vector<std::uint32_t> tokens(pf::chunk_rows + 10U);
    for (unsigned i = 0; i < tokens.size(); ++i) tokens[i] = (5U * i + 1U) % weights.config.vocab;
    const auto vec = [](std::span<const float> data) { return std::vector<float>(data.begin(), data.end()); };
    for (unsigned first : {0U, pf::chunk_rows}) {
        const unsigned n = first == 0U ? pf::chunk_rows : 9U;
        const auto input = std::span(tokens).subspan(first, n);
        const auto next = std::span(tokens).subspan(first + 1U, n);
        auto a = plain.begin(), b = resident.begin();
        const auto ref = eager.forward(*a, input, false, true, g4::HiddenDemand::all_rows, sp::TapRequest::host);
        const auto got = borrowed.forward(*b, input, false, false, g4::HiddenDemand::all_rows, sp::TapRequest::resident, true);
        const bool on_device = pf::lever_enabled(pf::lever_pinned_taps) && pf::lever_enabled(pf::lever_device_finite);
        CHECK(got.device_taps.valid() == on_device && got.tap_rows().empty() == on_device && got.last_logits.empty());
        if (!on_device) bytes(vec(ref.tap_rows()), vec(got.tap_rows()));
        bytes(vec(ref.hidden_rows()), vec(got.hidden_rows()));
        const sp::PromptRows rows{got.tap_width, shape.hidden, got.tap_rows(), got.device_taps, got.hidden_rows()};
        rows.validate(n, sp::TapRequest::resident, (got.levers & pf::lever_device_finite) != 0U);
        const auto stage = [&](const sp::PromptGroup& group) {
            if (group.device) direct.stage_device(group);
            else direct.stage_append(group.taps, group.positions);
        };
        // No resident tags or context may be visible on a failed target commit.
        refuses([&] {
            rows.append<df::block>(first, next, stage,
                [] { throw std::runtime_error("injected commit failure"); },
                [&] { direct.publish_append(); }, [&] { direct.discard_append(); });
        });
        CHECK(direct.frontier() == first && direct.reusable());
        refuses([&] { (void)direct.context_key(0, first); });
        rows.append<df::block>(first, next, stage,
            [&] { b->commit(n); }, [&] { direct.publish_append(); }, [&] { direct.discard_append(); });
        // Use the independent, one-group-at-a-time host tap API as the reference.
        a->commit(n);
        for (unsigned offset = 0; offset < n; offset += df::block) {
            const unsigned count = std::min(n - offset, df::block);
            std::array<std::uint64_t, df::block> positions{};
            for (unsigned j = 0; j < count; ++j) positions[j] = first + offset + j;
            host.append(ref.tap_rows().subspan(offset * ref.tap_width, count * ref.tap_width),
                        std::span(positions).first(count));
        }
        a.reset();
        b.reset();
        bytes(ref.last_logits, borrowed.last_logits());
        bytes(ref.last_logits, borrowed.last_logits()); // repeated reads reuse the deferred head range
        CHECK(plain.digest() == resident.digest() && host.frontier() == direct.frontier() && direct.frontier() == first + n);
        for (unsigned p = first; p < first + n; ++p) {
            for (unsigned layer = 0; layer < shape.layers; ++layer) {
                bytes(host.context_key(layer, p), direct.context_key(layer, p));
                bytes(host.context_value(layer, p), direct.context_value(layer, p));
            }
        }
        CHECK(host.draft(next.back(), first + n) == direct.draft(next.back(), first + n));
        bytes(host.selected_logits(), direct.selected_logits());
    }
}
} // namespace

void device_cycles() {
    resident_prompt();
    const auto model = fixture::tiny(1);
    const auto hw = g4::bind_host_weights(model);
    fixture::Tables tables(80);
    g4::gpu::DeviceTarget target(hw, tables.view());
    g4::gpu::Buffer embedding(std::size_t(hw.embedding.outputs) * hw.embedding.row_bytes);
    embedding.upload(hw.embedding.data, embedding.size());
    auto view = hw.embedding; view.data = embedding.as<std::uint8_t>();
    auto s = draft_fixture::shape(); s.hidden = hw.config.hidden;
    auto w = draft_fixture::weights(s); draft_fixture::Tables rope(80, s.head_dim);
    for (unsigned k = 0; k <= 7; ++k) {
        g4::gpu::DeviceStream speculative(hw.config, 80), serial(hw.config, 80);
        df::DeviceDrafter drafter(w, rope.view(), view, view);
        unsigned anchor = 1, greedy_anchor = 1, emitted = 0;
        df::Acceptance stats;
        while (emitted < 12) {
            auto txn = speculative.begin();
            const auto cycle = df::run_device_cycle(target, *txn, drafter, anchor, k, 12 - emitted, {}, &stats);
            for (auto token : cycle.verdict.emitted) {
                auto st = serial.begin();
                g4::RowPlan row{0, 0, st->frontier(), greedy_anchor, st.get(), 0, true};
                const auto out = target.forward_rows(std::span(&row, 1));
                unsigned best = 0;
                for (unsigned id = 1; id < out.vocab; ++id)
                    if (g4::better(out.logits[id], id, out.logits[best], best)) best = id;
                CHECK(token == best); st->commit(1); greedy_anchor = best;
            }
            anchor = cycle.next_anchor; emitted += unsigned(cycle.verdict.emitted.size());
            CHECK(speculative.digest() == serial.digest()); CHECK(drafter.frontier() == serial.frontier());
        }
        CHECK(stats.emitted == 12);
    }
}
