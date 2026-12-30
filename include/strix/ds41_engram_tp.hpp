#pragma once

#include "strix/lever_cache.hpp"
#include "strix/levers.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strix::ds41 {

// Engram output-row TP (only with two ranks and an F8 engram_kv, i.e. STRIX_DS41_F16_AS_F8; chunks of <= 8 rows): each
// rank computes half of the Engram projection's output rows (the same per-row kernel, so the same bits) and the halves are
// exchanged before the injection, instead of both ranks reading the whole ~160 MB weight. Default: on for every
// DeviceForward / BatchForward step of at most 8 rows, decode or prompt (in-process A/B, exact: R1 -2.1 %, verify windows
// R2 / R4 / R6 -1.5 / -1.0 / -1.0 %, R8 -0.6 %); STRIX_DS41_ENGRAM_TP=r1: single-row steps only (the previous default);
// =0: off; =1: also try DeviceForward / BatchForward steps of 9-16 rows pending device qualification; other values: warning, default.
// set_engram_tp(0 / 1) overrides the environment (the apps' --aba-flags engtp); -1 restores it.
inline std::atomic<int>& engram_tp_override() {
    static std::atomic<int> mode{-1};
    return mode;
}
inline void set_engram_tp(int mode) { engram_tp_override().store(mode, std::memory_order_relaxed); }
constexpr std::uint32_t engram_chunk_rows(std::uint32_t remaining) {
    return remaining < 8U ? remaining : 8U;
}

inline bool engram_tp(std::uint32_t rows) {
    int mode = engram_tp_override().load(std::memory_order_relaxed);
    if (mode < 0) {
        static ::strix::lever_cache<int> env_cache{[] {
            const char* v = ::strix::levers::raw("STRIX_DS41_ENGRAM_TP");
            if (v == nullptr || *v == '\0') return -1;
            if (std::strcmp(v, "0") == 0) return 0;
            if (std::strcmp(v, "1") == 0) return 1;
            if (std::strcmp(v, "r1") == 0) return 2;
            std::fprintf(stderr, "STRIX_DS41_ENGRAM_TP=%s ignored (0, 1 or r1): default\n", v);
            return -1;
        }};
        mode = env_cache.get();
    }
    if (mode == 0 || !rows) return false;
    return mode == 2 ? rows == 1U : rows <= (mode == 1 ? 16U : 8U);
}

}  // namespace strix::ds41
