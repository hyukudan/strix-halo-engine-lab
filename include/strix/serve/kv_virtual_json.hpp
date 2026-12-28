#pragma once

#include "strix/serve/json.hpp"
#include "strix/session/kv_virtual_config.hpp"

namespace strix::serve {
inline Json virtual_kv_json(const session::KvVirtualPlan& plan) {
    auto out = Json::object();
    out.set("status", Json("decode-plan-only"));
    out.set("uma", Json(plan.pool.uma));
    out.set("device_bytes", Json(std::uint64_t(plan.accounting.total_device_bytes)));
    out.set("host_l2_bytes", Json(std::uint64_t(plan.accounting.host_l2_bytes)));
    out.set("disk_bytes", Json(plan.accounting.disk_bytes));
    out.set("disk_dir", Json(plan.disk_dir));
    return out;
}
} // namespace strix::serve
