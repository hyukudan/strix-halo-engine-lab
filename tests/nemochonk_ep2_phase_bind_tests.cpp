#include "../src/models/nemochonk/nano_ep2_phase_bind.hpp"

using namespace strix::nemochonk::gguf_nano;
using namespace strix::core;
using Site = NanoJoinSite;
using Phase = Ep2JoinPhase;
using Wire = Ep2Join::Wire;

constexpr bool sweep() {
    for (unsigned c = 1; c <= 32; ++c) {
        for (auto phase : {Phase::Decode, Phase::Prefill}) {
            for (unsigned t : {1U, 8U, 9U, c, 2 * c, 129U}) {
                NanoTargetPhase p{phase, c, t, 4096, 1024, false, Wire::int8_g256, true};
                unsigned op = 0;
                for (auto site : {Site::Gdp, Site::Attention, Site::Dense, Site::Moe}) {
                    ++op;
                    auto plan = bind_nano_target_join(p, 7, site);
                    if (phase == Phase::Decode && t != c) {
                        if (plan) return false;
                        continue;
                    }
                    Ep2Join expected{phase, c, t, 112 + op, op == 4 ? 1024U : 4096U,
                                     Wire::int8_g256, true};
                    if (!plan || plan->shared_expert || plan->primary != expected) return false;
                    const auto bytes = expected.payload_bytes();
                    Ep2JoinRank a{0, plan->primary, bytes}, b{1, expected, bytes};
                    if (!ep2_join_agrees(a, b)) return false;
                    ++b.join.tag;
                    if (ep2_join_agrees(a, b)) return false;
                }
            }
        }
    }
    return true;
}

constexpr bool boundaries() {
    NanoTargetPhase p{Phase::Decode, 3, 3, 4096, 1024, true, Wire::bf16, false};
    const auto moe = [&] { return bind_nano_target_join(p, 2, Site::Moe); };
    auto d = moe();
    if (!d || d->shared_expert || d->primary != Ep2Join{Phase::Decode, 3, 3, 36, 5120,
                                                       Wire::bf16, false}) return false;
    p.direct = true;
    if (moe()) return false;
    p.direct = false;
    p.effective_wire = Wire::fp32;
    if (!moe()) return false;
    p.phase = Phase::Prefill;
    if (moe()) return false;
    p.effective_wire = Wire::int8_g256;
    auto f = moe();
    if (!f || f->shared_expert != Ep2Join{Phase::Prefill, 3, 3, 37, 4096, Wire::int8_g256, false} ||
        f->primary != Ep2Join{Phase::Prefill, 3, 3, 36, 1024, Wire::int8_g256, false}) return false;
    if (bind_nano_target_join(p, 0, static_cast<Site>(5)) ||
        bind_nano_target_join(p, ~0U, Site::Dense)) return false;
    ++p.hidden;
    if (moe()) return false;
    --p.hidden;
    p.rows = 0;
    if (moe()) return false;
    p.rows = 6;
    p.phase = Phase::VerifyK1;
    if (moe()) return false;
    for (auto phase : {Phase::Decode, Phase::Prefill}) {
        p.phase = phase;
        for (unsigned c : {0U, 33U, 64U}) {
            p.active_c = c;
            p.rows = c ? c : 1;
            if (moe()) return false;
        }
    }
    return true;
}

static_assert(boundaries());
int main() { return sweep() && boundaries() ? 0 : 1; }
