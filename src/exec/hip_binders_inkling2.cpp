// Inkling 2 Mini binders of the TOML spec path (hip_binders_inkling2.hpp): one per launcher row the spec's call-group
// leaders lower to, each binding the group's launch to the production call of the resident forward. The arguments
// are the call (group, copy kind), the visit and the walk; the thunk forwards to Inkling2StepCalls at enqueue time.
// Host code: the calls enqueue on the backend stream themselves, so the thunk needs no HIP runtime.
#include "exec/hip_binders_inkling2.hpp"

#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strix::exec {
namespace {

enum class Group : std::uint8_t { embed, copy, attn_input, attention, moe, bank, final_norm, head, pick };

struct CallArgs {
    Inkling2StepCalls* calls;
    const HipStepHost* step;
    HipStepOut* out;
    Group group;
    Inkling2Copy copy;
    Inkling2Visit visit;
    void run() const {
        switch (group) {
        case Group::embed: calls->embed(*step); return;
        case Group::copy: calls->copy(copy, visit); return;
        case Group::attn_input: calls->attention_input(visit); return;
        case Group::attention: calls->attention(visit); return;
        case Group::moe: calls->moe(visit); return;
        case Group::bank: calls->capture_bank(visit); return;
        case Group::final_norm: calls->final_norm(); return;
        case Group::head: calls->head(*step); return;
        case Group::pick: calls->pick(out); return;
        }
    }
};
static_assert(std::is_trivially_copyable_v<CallArgs>);

void thunk(std::span<const std::byte> bytes, const Grid&, void*) {
    if (bytes.size() != sizeof(CallArgs)) throw std::invalid_argument("inkling2 spec binder: argument bytes");
    CallArgs a;
    std::memcpy(&a, bytes.data(), sizeof(CallArgs));
    a.run();
}

// The group a leader stage opens (models/spec/inkling2-mini.toml `call`), by stage id.
struct Leader {
    std::string_view stage;
    Group group;
    Inkling2Copy copy = Inkling2Copy::save_core_entry;
};
constexpr Leader kLeaders[] = {
    {"embed", Group::embed},
    {"save_core_entry", Group::copy, Inkling2Copy::save_core_entry},
    {"restore_core_entry", Group::copy, Inkling2Copy::restore_core_entry},
    {"capture_boundary", Group::copy, Inkling2Copy::capture_boundary},
    {"save_block", Group::copy, Inkling2Copy::save_block},
    {"attn_read", Group::attn_input},
    {"query_input", Group::attn_input},  // leader on layer 0 (no attention-site readout)
    {"qkv", Group::attention},
    {"moe_read", Group::moe},
    {"capture_pass", Group::bank},
    {"readout", Group::final_norm},
    {"head", Group::head},
    {"pick", Group::pick},
};

KernelBinding bind(const HipBindContext& ctx, const Inkling2BindState& st, const LaunchBindingRequest& rq,
                   const LoweredStage& stage) {
    if (!st.calls) throw std::invalid_argument("inkling2 spec binder: no production calls");
    const Leader* leader = nullptr;
    for (const auto& l : kLeaders)
        if (l.stage == stage.stage) leader = &l;
    if (!leader) throw std::invalid_argument("inkling2 spec binder: " + stage.stage + " does not open a production call");
    if ((leader->group == Group::embed || leader->group == Group::head) && !ctx.step)
        throw std::invalid_argument("inkling2 spec binder: " + stage.stage + " needs the step host view");
    if (leader->group == Group::pick && !ctx.step_output)
        throw std::invalid_argument("inkling2 spec binder: the pick needs the executor output");
    const CallArgs a{st.calls, ctx.step, ctx.step_output, leader->group, leader->copy, inkling2_visit_of(rq)};
    KernelBinding k;
    k.fn = &thunk;
    k.args.resize(sizeof(CallArgs));
    std::memcpy(k.args.data(), &a, sizeof(CallArgs));
    k.identity = stage.entry ? std::string(stage.entry->identity) : "hip-native-" + stage.stage;
    k.exact_identity = k.identity + "/inkling2/" + stage.stage;
    k.predicted.launches = rq.launch.kernels;  // a group launch: the kernels its stages declare
    // Inkling2StepCalls reads host HipStepHost and performs host pick readback per step.
    k.capturable = false;
    return k;
}

} // namespace

Inkling2Visit inkling2_visit_of(const LaunchBindingRequest& request) {
    if (request.launch.stages.empty()) throw std::invalid_argument("inkling2 spec binder: launch without a stage");
    const auto index = request.launch.stages.front().instance;
    if (index >= request.plan.instances.size()) throw std::invalid_argument("inkling2 spec binder: stage out of range");
    const auto& here = request.plan.instances[index];
    return Inkling2Visit{here.layer, here.pass};  // the stage graph's visit (graph::instances over the schedule)
}

std::vector<HipStageBinder> inkling2_stage_binders(const HipBindContext& context, const Inkling2BindState& state) {
    std::vector<HipStageBinder> out;
    for (const auto& n : inkling2_binder_launchers())
        out.push_back({n.symbol, n.mode, [&context, &state](const LaunchBindingRequest& rq, const LoweredStage& stage) {
                           return bind(context, state, rq, stage);
                       }});
    return out;
}

} // namespace strix::exec
