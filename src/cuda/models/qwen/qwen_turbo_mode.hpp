#pragma once
// Internal per-thread scope for prefill profile defaults (strictly inside src/cuda/models/qwen/).
// Explicit environment variable values ("0"/"1"/etc.) always take precedence over profile defaults.
#include "strix/env_flags.hpp"

namespace strix::cuda::qwen_turbo_mode {

inline bool& tls_active() {
    thread_local bool active = false;
    return active;
}

inline bool active() { return tls_active(); }

struct TurboScope {
    bool prev;
    explicit TurboScope(bool on) : prev(tls_active()) { tls_active() = on; }
    ~TurboScope() { tls_active() = prev; }
    TurboScope(const TurboScope&) = delete;
    TurboScope& operator=(const TurboScope&) = delete;
};

// Returns -1 if env is unset/empty, 0 if explicitly off, 1 if explicitly on.
inline int env_override(const char* name) {
    const char* s = ::strix::envcfg::text(name);
    if (!s || !s[0]) return -1;
    return ::strix::envcfg::flag(name, false) ? 1 : 0;
}

inline bool flag_or_turbo(const char* name, int& cached) {
    if (cached == -2) cached = env_override(name);
    return cached >= 0 ? (cached == 1) : active();
}

}  // namespace strix::cuda::qwen_turbo_mode
