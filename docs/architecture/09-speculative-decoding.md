# 09 — Speculative Decoding

## Decision

Speculative decoding is an execution optimization, not a semantic mode.

For a fixed engine configuration, accepted speculative output MUST match the corresponding serial decoding contract.

## Per-regime drafter selector

`ArmSelector` schedules the drafters an engine binds for one greedy decode. An arm owns its
proposal policy and can price serial, lookup, learned drafts and combinations of lookup and
learned drafts. Lookup proposes continuations that already occur in the prompt or emitted
text. Each target verification pass decides the committed tokens under the active profile.
Idle arms follow those tokens so the selector can switch without restarting the sequence.

Startup resolves the tier, backend, execution route and admitted assets. The first arm starts
as incumbent. During decode the selector probes available alternatives and compares decayed
verified tokens per elapsed pass time, including draft and verification work. Losing probes
back off and an incumbent rate drop can trigger a new probe. An arm can require enough
accepted tokens or context room before it is eligible. `wins_ties` lets a challenger take over
when an extended probe leaves it close to the incumbent. An unavailable arm falls back to an
available one.

## Default drafting by route

Automatic drafting is the default for eligible greedy requests on the routes below.
The target tier, draft assets, context, state, lane count and verification cost decide
which proposals are available. The target always owns the emitted greedy tokens. A route
can take a one-row target step when it has no eligible or profitable proposal.

| Model | Default on supported routes |
| --- | --- |
| Qwen3.8-Flash-Next | Automatic MTP bundle discovery on CLI and serving routes that bind it, including RTX serving. Context lookup is available as a proposal where the route binds it. |
| Qwen3.8-27B | HIP CLI and TP pair discover compatible MTP weights. The RTX CLI and cohort can use in-model MTP with context drafts. The dense HIP cohort uses context drafts. |
| DeepSeek V4.1 Flash | Pair serving admits DSpark when the draft and required assets are available. RTX discovers the sidecar and applies its memory and expert-residency policy before loading it. |
| GLM-5.3 Flash | The HIP pair uses bundled MTP and eligible context lookup for CLI and greedy serving. Eligible RTX decode sessions also bind MTP and lookup. |
| MiniMax M3.1 Flash | Pair serving offers DSpark under its asset and inflight admission rules. Prompt lookup can run with or without DSpark. |
| Hy4-flash | Whole-model HIP CLI and server discover bundled MTP and the block drafter. TP binds learned proposals on rank 0. The layer-split decode route can use prompt copy proposals. |
| Inkling 2 Mini | HIP and RTX resident CLI and served lanes discover the MTP sidecar and eligible block drafter. The RTX auto selector leads with the block arm when admitted. Context lookup and draft width are bounded by route and live lanes. |
| Nemotron 3.5 Bolt E4B | The supported HIP CLI and server offer the MTP assistant and context lookup, subject to asset and lane admission. |
| ERNIE 5.5 Flash Preview | HIP generation and serving offer lookup and the checkpoint's DSpark assets where admitted. The pair's drafter rank must have the draft tensors. |

Use the model's documented controls to force an arm or request target-only decode.
In Inkling receipts, `dspark` identifies the MTP sidecar arm and `dflash2` identifies
the block arm.

| Route | Startup | After decode | Force an arm |
|---|---|---|---|
| Inkling CLI | `strix-speculation-drafter/v1` lines for `resident` and `resident-block` show asset discovery, explicit selection, or absence | `strix-speculation-selector/v1` lists arms, passes, tokens, wall time, probes and the final active arm | `--dflash off` keeps MTP. `--dflash DIR --dspark off` selects the block. `--speculation lookup` selects lookup, and `--speculation off` disables drafting |
| Hy4 CLI | `drafter dfly source=… arm=…` reports the resolved block shard and mode | `spec selector` reports arm counts, switches and fallbacks | `--dfly-arm sel` selects both, `--dfly-arm only` selects the block, and `--dfly off` keeps MTP. `--no-mtp` disables speculation |

See [Inkling 2 Mini](../models/inkling2-mini/README.md#tier-defaults) and
[Hy4-flash](../models/hy4-flash/README.md#tier-defaults) for asset and route constraints.
See [serving integration](../engine/serving/serving.md#drafter-selection-in-serving)
for per-lane selection and verification.

## Required state

A speculative step may affect:

- logits;
- KV;
- recurrent state;
- short history;
- sparse index state;
- n-gram history;
- RNG state.

Verification and rollback MUST cover every affected state class.

## Draft depth

Draft depth SHOULD be bounded and may adapt to measured acceptance and cycle cost.

The controller SHOULD optimize completed-token time, not acceptance rate alone.

Depth zero MUST be an explicit candidate. Speculation SHOULD disable itself when the estimated full-cycle cost is worse than qualified serial decode.

A useful decision model is equivalent to:

```text
cost_per_committed_token(depth) =
    (proposal
     + verification
     + commit_or_replay
     + uncovered_communication
     + control_overhead)
    / expected_committed_tokens
```

Timing categories MUST be defined so overlapped work is not double-counted.

A deeper draft chain is useful only if the expected accepted work exceeds its additional proposal, verify and rollback cost.

Controller state SHOULD be conditioned on factors that materially change cost or acceptance, such as context class, concurrency, verify width, routing distribution, numerical plan and distributed topology.

The controller SHOULD use bounded exploration and hysteresis so noisy measurements do not cause rapid oscillation between depths.

When multiple proposal mechanisms are available, measurements are identified by
the pair `(proposal_identity, depth)`. Different drafters MAY therefore compete
at the same verify depth, and hysteresis applies to the concrete drafter/depth
choice. Depth zero remains the unique proposal-free serial target baseline.

## Greedy mode

Greedy speculative decoding SHOULD be qualified first because it provides the simplest exact-replay contract.


## Greedy acceptance contract

Greedy verification is now a pinned semantic contract.

For a draft of length `N`, the target evaluates `N + 1` greedy token
selections:

1. compare each draft token with the target-selected token at the same position;
2. accept only the contiguous matching prefix;
3. append exactly one target-selected bonus token at the first mismatch position;
4. if all `N` candidates match, append the target-selected token at position `N`;
5. crop the resulting continuation to the remaining length budget;
6. crop inclusively at the first EOS token when applicable;
7. recompute accepted candidate matches as `valid_token_count - 1`;
8. discard target-side speculative state for
   `candidate_length - accepted_matches` candidate positions.

With zero matches, the cycle reduces to one normal target token.

The verification contract is independent of the proposal mechanism. An MTP
predictor, prompt lookup or another qualified drafter may propose tokens, but
the unchanged target owns acceptance.

## Sampling

Sampled speculative decoding MUST NOT be enabled until RNG semantics are fully specified.

The random stream MUST be stable with respect to:

- seed;
- absolute token position;
- request identity;
- sampling-policy identity;
- rejected drafts;
- batching.

The engine uses a stateless counter-based RNG key rather than a mutable cursor.
Every random value is addressed by
`(seed, request_identity, sampling_policy_identity, absolute_position, draw_class, draw_index)`.
The draw classes are distinct for the serial target sample, draft acceptance,
and residual fallback. As a result, acceptance/rejection work at one position
cannot consume or shift the serial target draw at that or any later position.

Rejected speculative work MUST NOT consume randomness that changes the serial result.

The lossless sampled verifier uses the classical per-token rule. For target
probability `p(y)` and draft probability `q(y)` of proposed token `y`,
accept with probability `min(1, p(y) / q(y))`. At the first rejection, sample
the replacement from the normalized residual distribution `max(0, p - q)`.
Acceptance uses the `draft_acceptance` draw class, residual replacement uses
`residual_fallback`, and ordinary target sampling uses `serial_target`.
Because each draw is counter-addressed, these streams never advance one
another.

## Proposal semantics

A proposal mechanism MAY be cheaper or more restrictive than the target model, including a reduced proposal vocabulary or approximate predictor, provided the unchanged target verifies every emitted token under the declared sampling contract.

A proposal optimization MUST NOT restrict the target model's own vocabulary, logits or sampling distribution.

Proposal-specific caches and weights MUST be included in memory admission and in the speculation cost model.

Draft lifecycle metadata is runtime-owned. A stateful drafter MUST bind its
proposal state to an explicit proposal/checkpoint identity and to the target
runtime compatibility identity. The runtime tracks whether that state is
synchronized, actively proposing, awaiting reconciliation, or poisoned.
Backend code may inspect this metadata but MUST NOT mutate it.

A positive-depth proposal failure or failed post-target reconciliation poisons
the drafter state. This MUST NOT disable the depth-zero target baseline.

For MTP-backed proposal, the binding reuses the model manifest/content identity
and selects only tensors explicitly classified as MTP. Proposal compatibility
identity excludes physical relocation; pointer/storage/allocation changes are
tracked by a separate physical binding identity. This binding is structural and
does not imply semantic or hardware qualification.

The pinned official configuration fixes a structural MTP envelope: one
full-attention predictor layer, shared token embeddings, no explicit
hidden-state source layer and the base attention geometry. This is represented
separately from forward semantics. The semantic contract is split into independent gates. Input fusion is now
resolved by an independent host oracle: normalize embedding and wide hidden,
project the embedding once, reshape the wide hidden into `hc_count` independent
streams, apply the shared hidden projection to each stream and add the projected
embedding to every stream. The next-step draft state is also pinned: preserve the post-block wide
hyper-connection residual, one row per request, before the final head mixer
collapses it for logits. For the pinned model this state width is
`4 * 2560 = 10240`. QSA block pooling/scoring and selection are independently oracled including
pooled-key RMSNorm and block-start RoPE. The pinned upstream forward uses
`torch.topk`, whose tied indices are not stable; the engine therefore defines
one reproducible completion of that otherwise undefined case: descending score,
then lower compressed-block index. Serial and MTP MUST use the same rule.

The final MTP output mixer reuses the independently oracled gated-residual
formula without injection. If the MTP manifest contains exactly one explicit
`shared_head` tensor, that checkpoint binding is considered resolved; otherwise
the target-output fallback remains unresolved. A structural compiled MTP plan
may be created in either case, but it MUST remain non-executable while any
readiness blocker remains. The complete contract therefore remains
`forward_semantics_resolved=false`, and executable MTP plan construction MUST
fail while that flag is false. A manifest-only audit may classify combiner,
hyper-connection, attention and MoE tensor families without claiming that those
families determine the canonical forward.

The host runtime also provides a bounded prompt-lookup proposal path. It matches
the current suffix n-gram against the most recent non-overlapping prior
occurrence and proposes only tokens already present in retained history. Its
history capacity is explicit and bounded. Prompt lookup changes proposal cost
and acceptance only; every emitted token remains target-verified.

Before invoking any positive-depth drafter, the wrapper MUST preflight the target
runtime/session. Effective proposal depth is bounded by the requested depth,
remaining allocated/model context and `token_budget - 1`, preserving room for
the mandatory target-produced bonus token.

## Verification

Verify kernels SHOULD evaluate candidate rows in parallel while preserving each row's serial arithmetic.

Verification MUST have a deterministic first-mismatch rule.

## Commit

Only accepted tokens may mutate committed state.

The runtime SHOULD prefer minimal snapshots plus accepted-path replay/recompute over full-state cloning when recurrent state is large.

## Metrics

The runtime SHOULD expose:

- proposed tokens per cycle;
- accepted tokens per cycle;
- acceptance distribution by depth;
- proposal cost;
- verify cost;
- rollback cost;
- net tokens per second;
- serial baseline cost;
- estimated and measured cost per committed token;
- state bytes written or retained for rollback;
- routed-expert overlap where MoE materially affects verification cost;
- exposed communication time in distributed mode.

Speculation MUST be disabled automatically or by policy when it loses against serial decode.


### Distribution qualification

Before sampled speculation can enter the stateful executor, the portable verifier is qualified over many independently keyed requests. The gate checks two invariants for a fixed target/draft pair: the emitted token marginal converges to the target distribution `p`, and the draft-token acceptance rate converges to `Σ_i min(p_i, q_i)`. The sample population is deterministic because request identities define independent counters; tolerances are qualification gates, not runtime heuristics.
