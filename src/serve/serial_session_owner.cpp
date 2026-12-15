#include "strix/serve/serial_session_owner.hpp"

namespace strix::serve {
SessionHooks SerialSessionOwner::owner_hooks(std::function<void(const GenerationStats&)> observe) {
    SessionHooks h;
    h.control_turn = [this](SessionRuntime& owner) { turn(owner); };
    // The existing GenerationEngine owns its complete request admission ABI.
    h.native_validate = [](const GenerationJob&) {};
    h.validate = [](const GenerationJob&) {};
    h.disable_native_cache = true;
    h.serial_queue_protocol = true;
    h.serial_observe = std::move(observe);
    return h;
}
SerialSessionOwner::SerialSessionOwner(GenerationQueue& queue, GenerationEngine& native,
    std::function<void(const GenerationStats&)> observe)
    : native_(native),
      engine_(native.context_tokens(), 1, "serial native-control owner has no generic state execution",
              native.supports_sampling(), 1U, native.supports_embed_rows(),
              native.supports_logit_transforms(), native.supports_thinking_budget()),
      leases_(1, 1, engine_.logical_hooks()),
      runtime_(queue, engine_, leases_, NativeControlEngine::retention_disabled(), owner_hooks(std::move(observe))) {}

void SerialSessionOwner::turn(SessionRuntime& owner) {
    if (!owner.reserve_serial(true)) return;
    auto lease = owner.activate(0, true);
    GenerationStats stats;
    std::string error;
    if (owner.ticket_cancelled(lease.state)) stats.finish = "cancelled";
    else {
        // One request copy at admission. Terminal receipts move once; token
        // publication never copies receipts or native state.
        auto job = lease.taken.job;
        job.on_tokens = [&owner, h=lease.state](auto ids) { return owner.publish(h, ids, true, true); };
        job.on_admitted = [&owner, h=lease.state] { owner.notify_admitted(h); };
        job.on_progress = [&owner, h=lease.state](auto p) { owner.publish_progress(h, p); };
        try { stats = native_.generate(job); }
        catch (const GenerationRequestError& e) { stats = e.stats; error = e.what(); }
        catch (const std::exception& e) { error = e.what(); }
        catch (...) { error = "engine failure"; }
    }
    owner.complete_native(lease.state, std::move(stats), std::move(error));
}

} // namespace strix::serve
