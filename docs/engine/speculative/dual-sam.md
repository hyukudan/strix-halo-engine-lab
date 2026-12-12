# Dual-SAM host drafting

Dual-SAM is opt-in. It predicts continuations of a token suffix using an immutable prompt index and a
request-local generation index. Both run on the host. The standalone drafter needs no weights or device
allocations. The target still needs its usual model, state and admitted verification workspace.

## Selection

| Shared serial CLI | `STRIX_SPEC_DUAL_SAM` | On a weak match |
|---|---|---|
| `--speculation dual-sam` | `standalone` or `1` | Verify the pending token alone |
| `--speculation dual-sam-hybrid` | `hybrid` | Offer the admitted model chain to the existing depth selector |
| Existing modes | `off`, `0` or unset | Keep the existing drafter policy |

The shared CLI's explicit mode takes precedence over the environment, except that `auto` inherits it.
`--speculation off`, `--no-mtp` and the master `STRIX_MTP=0` select target-only decoding.
Explicit `lookup` retains the existing lookup diagnostic. Hybrid can use a bound MTP or DFlash chain.
If the model chain is unavailable or unprofitable, it can take a serial step.

Use `SamConfig` on `ProposerConfig::dual_sam`, `CohortConfig::LaneSpeculation::dual_sam` or the grouped
linear lane. Serving uses the existing lane or context draft grant and reports the drafter on the lane
receipt. A route still needs a serial-equivalent target window and prefix commit. A sampled route also
needs the target's sampling rule and row access. Backend-specific launchers can have narrower limits or
an independent decode loop. A shared implementation alone does not qualify those bindings.

## Index and width

The first commit to a context proposer supplies the prompt. Commit only emitted target IDs after that.
A prefix owner can retain `make_sam_prompt` or `sam_prompt()` and pass it as `SamConfig::prefix`.
Reuse checks the retained tokens at their original offsets and the memory budget. New turn tokens go
into the private generation index. A mismatch rebuilds the prompt. The prefix handle contains no KV,
sampling state or mutable generation history.

The longer suffix wins. On a tie generation wins, then the latest earlier end supplies the next IDs.
`hit_count` counts usable earlier ends in the winning index. Prompt copies end at the prompt boundary.
Generation can repeat an observed period. The low-level proposal holds up to 16 IDs. The shared block
width K counts **all** rows including the anchor, so K = 16 carries at most 15 drafts.

The default minimum match is four tokens. Matches of 4, 8 and 16 tokens allow 4, 8 and 16 rows
respectively. An acceptance EMA with weight 1/2 for the last window limits the width. Below 35% it
allows one row, below 60% four, below 85% eight, and otherwise sixteen. A window below 25% acceptance
immediately backs the copy path down to one row. The next matching one-row step scores a shadow guess
against the emitted target ID. The remaining output budget, continuation, serving grant and target
limits can reduce the width further.

The default state budgets retain up to 262,144 prompt tokens and 32,768 generated tokens. Oversized
prompts retain their tail. A full generation arena evicts its oldest half and rebuilds the retained half
in place. Sparse transitions give expected linear construction and amortized constant-time extension
on a forward stream. Match length is a cursor read. Exact generation support can visit the winning
suffix's earlier ends, with reuse for frequently queried states. Storage is reserved at initialization.
`rewind` moves the cursor in constant time within the retained generation range. A divergent append or
hypothetical query reclaims abandoned edits once. Verification itself inserts no rejected tokens.

## Exactness and evidence

Every verified row selects the target token at its absolute position. Keep the matching prefix and the
row selecting the correction or bonus. A selected stop is emitted without consuming its input row.
Greedy equality requires the same target arithmetic and tie rule as serial decoding.

For a deterministic draft x and a target distribution p, accepting when the target draw equals x has
probability p(x). On rejection the target draw already has distribution p conditioned on a token other
than x. This is the normalized positive residual for a point proposal. Each position therefore retains
p, with zero total variation from the serial target. Match confidence controls scheduling only.

`strix-spec-dual-sam-tests` checks the indexes against an exhaustive suffix search, branching and
eviction, allocation reuse, scripted greedy and sampled streams, and an enumerated residual law.
The CLI and cohort fixtures check shared entry points. Native token, logit and state identity and
complete-workload timing remain per-binding gates. No default or performance qualification changes.
