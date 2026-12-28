# Retrieval before neural drafting

The shared [HybridArbiter](../../../include/strix/spec/hybrid_proposer.hpp)
owns one stream of committed token IDs. Seed it with the prompt and pending
greedy token. Call `begin(limit)` before launching a neural block. A false
return skips the launch. Pass the admitted neural prefix, possibly empty,
to `finish`. The result is a proposal only.

A suffix of four to seven matching tokens yields up to four or five proposals
according to recent retrieval acceptance. Eight matching tokens allow up to
seven proposals. A neural prefix can gain up to two tokens from a matching
four-token suffix. A confidence veto or two complete rejections trigger two
windows of short lookup using three tokens or a two-token frequency sample.
The index retains 131072 tokens and inspects up to 32 occurrences per chain.
It compares token IDs before copying. The lookup-only backend selects this
index with `PromptLookupDraftConfig::hybrid()`.

The target verifies the anchor and proposed rows in order. Only the matching
prefix and target correction or bonus enter the output history. The target
and drafter consume the anchor and matched rows once. The correction or bonus
is the next pending anchor. Never append speculative rows to the index.

## DS41 bindings

Use `--hybrid-proposer` or `--no-hybrid-proposer` on the CUDA replica or
DSpark host and HIP rank tools. Fast and turbo enable retrieval. The CUDA
replica also enables it with native experts and file tier requested. Baseline,
forced verification probes and chained block experiments retain their own
policies. CUDA controller windows admit up to seven proposals with
`--max-rows 8`. Fixed chat benchmark phases retain their fixed neural width.
Session proposals respect the session cap. A controller with measured costs
can veto an unprofitable neural prefix. DSpark produces a block in one call,
so a post-launch veto cannot recover the cost of that call.

On supported native CUDA three-tier runs, `--census` records
`shadow_not_ready_by_depth`, `shadow_service_ms` and `shadow_rows`.
The first eight routed layers count new physical IDs without a ready device
slot at export. The estimate uses prior observed disk wait per read and
prefix survival. Readiness alone cannot distinguish every host landing or
storage volume. This diagnostic never suppresses a read or changes a cursor.

CPU tests cover greedy parity and the shared screened head's six-bit plane.
The DS41 target retains its full head. Device token, logit, state and workload
qualification remain open.
