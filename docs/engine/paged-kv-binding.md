# Paged KV and paged lookup: engine binding

Status: the binding layer and its switches exist; no launcher reads the pool yet. Every switch below is
opt-in and unset by default, so a run without them is the incumbent path, byte for byte. The host
suite and the HIP fixture cover the binding with no model; no device receipt, gate or timing exists.

The Qwen prefill attend reads the block-tiled page layout through its own switches, from a per-call
image of the contiguous KV rather than from the pool: see
[block-tiled KV source of the prefill attend](prefill/qsa-attend-kv-tiled.md). `STRIX_PAGED_KV_MODE`
stays refused on that engine until its decode reads the pool.

The model families that bind these switches, and what each route refuses or declines by name, are
listed in [engine multipliers on the model families](family-multipliers.md).

## Switches

| switch | values | default | tier |
|---|---|---|---|
| `STRIX_PAGED_KV_MODE` | `off`, `exact_bf16`, `fast_f16v`, `fast_hybrid_int8`, `turbo_int8` | `off` | per value, below |
| `STRIX_PAGED_KV_SINK_PAGES` | 0 .. 16384 (64-token pages) | 4 | FAST (hybrid only) |
| `STRIX_PAGED_KV_RECENT_PAGES` | 1 .. 16384 (64-token pages) | 4 | FAST (hybrid only) |
| `STRIX_PAGED_TRIGRAM_LOOKUP` | `0`, `1` | `0` | FAST, TURBO |

`STRIX_PAGED_KV_MODE` selects the slot form of the 64-token block-tiled paged KV pool
(`include/strix/session/paged_kv_mode.hpp`):

| value | pages of a slot | identity | admitted by |
|---|---|---|---|
| `off` | incumbent contiguous KV | none | every tier |
| `exact_bf16` | BF16 K and V (a permutation of the canonical rows) | `kv-bf16-block64-v1` | EXACT, FAST, TURBO |
| `fast_f16v` | BF16 K, FP16 V | `kv-f16v-block64-v1` | FAST, TURBO |
| `fast_hybrid_int8` | sink and recent pages BF16, middle pages int8 | `kv-int8-hybrid-s<S>-r<R>-v1` | FAST, TURBO |
| `turbo_int8` | int8 K and V, one FP32 scale per plane, kv head and token | `kv-int8-block64-v1` | TURBO |

A value below its tier is refused with the variable, the value and the identity in the message; it
is never downgraded. A baseline run refuses every bound value. An unknown value is rejected. The
sink and recent counts belong to `fast_hybrid_int8` only: set with any other mode they are refused.
Both counts enter the identity (`kv-int8-hybrid-s4-r4-v1` for the defaults), so two policies never
share a cache or receipt key.

The generated lever registry lists `STRIX_PAGED_KV_MODE` at `exact`, the lowest tier that admits a
bound value; the per-value gate above is `strix::paged_levers::kv_tier_refusal`.

`STRIX_PAGED_TRIGRAM_LOOKUP=1` requests the paged-history trigram lookup drafter
(`paged-trigram-lookup-v1`) ahead of the neural drafter. It proposes drafts only: the target verifies
every token, so the emitted ids equal the lookup off. FAST and TURBO admit it; EXACT declines it
until an identity receipt covers its verify windows. A sampled selection, a route without the native
prefix window and a verify window without a draft row decline it by name.

The resolver is `include/strix/paged_levers.hpp`; the resolved values are recorded for
`--print-effective-config`.

## Binding layers

| piece | home |
|---|---|
| mode, tier and identity of a slot form | `include/strix/session/paged_kv_mode.hpp` |
| switches and profile gate | `include/strix/paged_levers.hpp` |
| KV slot lifecycle and the page work of each step | `include/strix/attn_core/paged_kv_engine_adapter.hpp` |
| statements and HIP launches of that page work | `src/attn_core/paged_kv_engine_exec.hpp` |
| lookup admission, sizing, history lifecycle, lane retirement | `include/strix/spec/lookup/paged_lookup_engine_adapter.hpp` |
| HIP mirror of the lookup images | `src/spec/lookup/paged_lookup_engine_hip.hpp` |
| lookup decode binding (owner, slots, queued appends, device seam) | `include/strix/spec/lookup/paged_lookup_draft.hpp` |
| HIP device of that owner | `src/spec/mtp/hip/hip_mtp_paged_lookup.hip` |

### KV lifecycle

Rows `[0, committed)` of a slot are committed model input; rows `[committed, length)` are the
tentative rows of the step in flight.

| session event | adapter call | page work returned |
|---|---|---|
| slot acquired | `open` | none |
| prompt chunk or verify window evaluated | `append(rows)` | the positions to store (BF16 bits) |
| step decided | `commit(length)` | demote (hybrid), then seal the completed blocks |
| step cancelled | `rollback` | none |
| shorter prefix restored | `rewind(length)` | at most one promotion (hybrid) |
| slot released | `close` | none |

Only committed blocks are sealed and only committed pages are demoted, so rejected draft rows have
nothing to undo: the length goes back and the next rows overwrite them. The demotions of a commit
run before its seal: the page table a commit returns already names the int8 page of every demoted
page, so the key of a block that completes and leaves the recent window in the same commit is
written into the trailer of its int8 page. `install_session_hooks` chains `open`, `close` and
`truncate` onto an engine's existing `session::Hooks`.

### Lookup round

The history of a slot is its committed model input. A round passes each lane's slot, pending token
and room (`lane_room`: the verify window minus the anchor, bounded by the remaining context and
output budget) and receives one proposal per lane plus the retirement: a bit mask of the lanes that
draft from their proposal and the ascending list of lanes the neural drafter still serves. The copy
is 15 tokens up to 4 lanes and 7 beyond, so the 15-token copy needs a 16-row verify window. Draft
rows never enter the history: a rollback changes nothing, a rewind rebuilds the slot's index from
the tokens kept.

## Checks

- `tests/paged_engine_binding_tests.cpp`: switches, tier gates, identities, registry rows, both
  adapters, and the end-to-end scenario for every bound mode at 1, 4 and 8 lanes with the lookup on
  and off (equal emitted ids, equal reader values and sealed keys).
- `tests/hip_paged_engine_binding_tests.hip` (built with `-DSTRIX_BUILD_PAGED_KV_LOOKUP_FIXTURES=ON`):
  the same scenario with every piece of page work and every lookup round repeated on the device and
  compared with the host byte for byte.
