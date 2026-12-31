#pragma once
// Prompt-time MTP (layer 45) teacher forcing: which stages a chunk's drafter pass runs. Host only (no HIP).
// One definition for the engine (engine_prefill.hip / engine_verify.hip), the prefill path's cache-only DSA form
// (glm_pf_path.hip), the route receipt (apps/glm_route_levers.hpp) and the host contract test
// (tests/glm_mtp_trim_cpu_tests.cpp).
//
// Layer 45 is a DSA layer (MLA latent + indexer keys; no KDA recurrence). A teacher-forced prompt row
// leaves two kinds of result:
//   * cache producers: eh_proj -> in_norm -> kv_a -> latent norm -> wk / gate -> dsa_append_rows (latent, index key,
//     index gate, pooled keys). These are the slot's layer-45 state, read by every later drafter step and serialized by
//     the state snapshot (for_each_state_region).
//   * the row output m_h (q path, indexer weights_proj / selection, sparse attention, o-proj, two all-reduces, router,
//     MoE, head_norm). No caller reads it for a prompt row: the vocabulary head never runs on prompt drafter rows, and
//     the terminal row is recomputed in full by the single-row seed (mtp(..., bootstrap)) which overwrites m_h.
// Trimmed, a prompt pass runs only the cache producers, with the same kernels on the same inputs, so the cached
// bits are unchanged; the full pass is kept for every row whose output is consumed (consumed_rows != 0, the
// decode drafter and verify replays never take this plan) and for paths without a cache-only DSA form (KV shard).
// The indexer projection group of the cache-only form runs wk and gate only (kCacheIndexQuery): weights_proj feeds the
// indexer selection alone. Each projection of the group is its own ascending-k chain (dense rows v3 / v4 FMA chains,
// or one WMMA chain per row tile and column tile on the FAST idxproj route), so dropping the third job leaves the
// key and gate bits unchanged.
// The flag readback and the stream synchronization stay where the full pass has them (after every piece, per member
// of a grouped prompt): the trimmed pass has the lifecycle of the full pass, minus its work.
// Flag semantics: the full pass also raised the drafter flag for non-finite values in the stages it no longer runs
// (attention, router, MoE) and that flag reached the seed as `inherited_flag`. Trimmed, only the cache producers can
// raise it. Nothing consumed those rows' outputs, so no consumed value changes; a pathological non-finite that only
// the skipped stages would see is no longer reported.
//
// Default ON (an EXACT schedule change: cache, logits and tokens bitwise equal to the full pass on the pair).
// STRIX_GLM_PF_MTP_TRIM=0 restores the full pass; --baseline / STRIX_GLM_BASELINE=1 sets it to 0 (glm_rank_defaults
// env item pf-mtp-trim). Both ranks must run the same value: the trimmed pass issues no collective, the full pass two
// (the pair hello and the route fingerprint carry it).
#include "strix/env_flags.hpp"

namespace strix::glm::mtp_trim {

inline constexpr const char* kEnv = "STRIX_GLM_PF_MTP_TRIM";

// Whether the cache-only DSA form computes the indexer query projections (weights_proj -> wh_): never, nothing reads
// them without the selection. GlmPfPath::dsa_cache passes this to its projection group.
inline constexpr bool kCacheIndexQuery = false;
// Jobs of the DSA indexer projection group {wk, gate, weights_proj} (dsa_index_projections).
constexpr unsigned index_projection_jobs(bool query) { return query ? 3U : 2U; }

// The switch's value form: on unless exactly "0" (unset, empty and any other text keep the default trimmed pass).
inline bool requested_from(const char* raw) { return !::strix::detail::env_flag_matches(raw, "0", ::strix::EnvFlagMatch::exact); }

// Process-wide request (read once).
inline bool requested() {
    static const bool on = [] {
        const char* raw = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_PF_MTP_TRIM");
        const bool enabled = requested_from(raw);
        ::strix::envcfg::record("STRIX_GLM_PF_MTP_TRIM", raw, enabled ? "1" : "0");
        return enabled;
    }();
    return on;
}

struct Inputs {
    bool requested = false;       // STRIX_GLM_PF_MTP_TRIM (default on)
    bool prompt = false;          // prompt-time teacher forcing (pfc), not a decode drafter step or a verify replay
    unsigned consumed_rows = 0;   // rows of the pass whose m_h a caller reads (prompt passes: 0)
    bool cache_form = false;      // the PrefillPath has the cache-only DSA form for this layer's state
};

enum class Reason { off, decode, consumed, no_cache_form, no_mtp, wrong_route, trimmed };

struct Plan {
    bool cache_only = false;   // run only the cache producers (no q path, attention output, all-reduce, MoE)
    unsigned collectives = 2;  // all-reduces of the pass (both ranks must agree)
    Reason reason = Reason::off;
};

constexpr Plan plan(const Inputs& in) {
    Plan p;
    if (!in.requested) return p;
    if (!in.prompt) { p.reason = Reason::decode; return p; }
    if (in.consumed_rows != 0) { p.reason = Reason::consumed; return p; }
    if (!in.cache_form) { p.reason = Reason::no_cache_form; return p; }
    p.cache_only = true;
    p.collectives = 0;
    p.reason = Reason::trimmed;
    return p;
}

// What prompt drafter rows of this process run (the route receipt's effective value): the request, MTP on, the
// exact chunked prefill path (prefill_mtp refuses any other), and an unsharded DSA state (the KV shard has no
// cache-only form).
struct Route {
    bool requested = false;
    bool mtp = false;
    bool chunked_prefill = false;  // prefill "gemv": the only path that teacher-forces prompts through prefill_mtp
    bool kv_shard = false;
};

constexpr Plan route_plan(const Route& r) {
    Plan p;
    if (!r.requested) return p;
    if (!r.mtp) { p.reason = Reason::no_mtp; return p; }
    if (!r.chunked_prefill) { p.reason = Reason::wrong_route; return p; }
    Inputs in;
    in.requested = true;
    in.prompt = true;
    in.consumed_rows = 0;
    in.cache_form = !r.kv_shard;
    return plan(in);
}

constexpr const char* reason_name(Reason r) {
    switch (r) {
        case Reason::off: return "off";
        case Reason::decode: return "decode";
        case Reason::consumed: return "consumed-rows";
        case Reason::no_cache_form: return "no-cache-form";
        case Reason::no_mtp: return "no-mtp";
        case Reason::wrong_route: return "no-chunked-prefill";
        case Reason::trimmed: return "trimmed";
    }
    return "?";
}

}  // namespace strix::glm::mtp_trim
