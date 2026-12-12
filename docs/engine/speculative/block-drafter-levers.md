# Block drafter levers

The resident block drafter and its post-mix adapter use `profile::drafter::kLevers`
(`include/strix/profile/drafter.hpp`). CLI and HTTP resolve the switches from the same table.
The table defaults to off on every tier. A model can supply the shortlist default described below.
Incompatible head and attention requests are refused at startup. The post-mix receipt records the
requested and effective schedules.

| Switch | Lever | Class | Runs under | Identity of `1` | Pending |
|---|---|---|---|---|---|
| `STRIX_DRAFT_SPLITKV_WINDOW` | `draft.split-kv-window` | bit-changing | TURBO, HIP | `split-kv-window-wmma@1` | integrated-preset speed receipt |
| `STRIX_DFLASH_SPLIT_HALF` | `draft.split-half` | bit-changing (schedule of `draft.split-kv-window`) | TURBO, HIP, with `STRIX_DRAFT_SPLITKV_WINDOW=1` | `split-kv-window-wmma@1+half-tiles@1` | device fixture (half-tile records == stored 16-row records), ISA reading of the G = 8 program |
| `STRIX_DFLASH_SHORTLIST_HEAD` | `draft.shortlist-head` | bit-changing | FAST / TURBO, HIP | `shortlist-head-fma8-reference@1` | acceptance receipt against the full head; binding to the shared LM-head family |
| `STRIX_DFLASH_RAGGED_HEAD` | `draft.ragged-head` | EXACT schedule | every tier and backend | `v1` (incumbent) | timing receipt |
| `STRIX_DFLASH_TAP_RING` | `draft.tap-ring` | EXACT candidate | post-mix, finite window | `post-mix-tap-ring@1` | tap, proposal and target identity across wrap |
| `STRIX_DFLASH_TAP_BATCH` | `draft.tap-batch` | EXACT candidate | post-mix, multiple rows in a step | `post-mix-tap-batch@1` | padded and compact copies, end-to-end timing |
| `STRIX_DFLASH_TAP_TAIL` | `draft.tap-tail` | EXACT candidate | post-mix, known prompt with a finite window | `post-mix-tap-tail@1` | long, short and restored requests on one lane |
| `STRIX_DFLASH_SURVIVAL_FEEDBACK` | `draft.survival-feedback` | EXACT schedule candidate | adaptive greedy block verification with width cuts | `draft-survival-feedback@1` | target identity and timing by acceptance regime |

## Post-mix storage, copies and draft width

Set one switch to `1` before startup. Unset it or set it to `0` to restore that schedule.
See the [same-build A/B procedure](../../../tools/bench/post_mix_ab.md) for admission, identity and timing checks.
`--baseline` suppresses all four. The model's existing draft route and profile restrictions still apply.
The schedules remain experimental pending same-build device checks. None changes the target's arithmetic.

* **Tap ring.** Allocate the next power of two covering the preceding context window and a full draft
  block when it saves storage. Otherwise keep the flat allocation. Logical positions, rotary indices and
  committed frontiers stay absolute. A speculative overwrite retires the old position even on rejection.
  A restart invalidates old taps. Missing history after restore delays drafting until the window is complete.
  `taps.ring` is the physical slot count, or zero for flat storage. `taps.positions` is the logical capacity
  and `taps.bytes` covers only the raw tap plane.
* **Step-local copies.** Resolve every row and coalesce runs with a common pitch, producer, allocation
  generation, layer and element type. Flush before the target reuses its step storage. Discontinuities
  split runs. Compare `taps.rows` with `taps.launches` and check `taps.pitched` for padded allocations.
  A serial producer can have equal row and launch counts with this switch enabled.
  The ring and batch copies and the ring graph reader use a shared integer
  [row index](../../../include/strix/core/row_index.hpp). The host computes an exact division plan
  once per launch. A high-word product and at most one remainder correction recover the local
  coordinates. Runs split before the element count exceeds 32 bits. Wider graph shapes stay eager.
  A power-of-two mask wraps only the physical slot. Source pitches and address arithmetic retain
  their full width.
* **Prompt tail.** The server receives a new prompt length at admission. Keep position zero as a sequence
  marker and skip rows before the first draft's window. On a long prompt, even the row-context lookups
  of an early tile can be skipped after inspecting its first row. CLI already limits copies to that suffix.
  Prefix restoration does not supply missing tap data. Check `taps.tail` and `taps.rows` over a cold request,
  a warm request and a shorter unrelated request.
* **Survival feedback.** Start each request with the existing logistic forecast. At each draft depth compare
  the decayed odds of observed matches with the odds predicted on those same trials, adding one hit and
  one miss to both. Multiply the next forecast's odds by the ratio. The proposal cut and the launch planner
  use the same forecast. Only leading matches and the first observed rejection count. Unverified tails,
  foreign proposals and the new anchor of a carried pass supply no evidence. The `survival_feedback`
  receipt reports `reached` trials, `accepted` matches, and sums of squared errors before and after the
  correction. Divide each sum by `reached` only when positive. A lower error alone establishes no speed gain.
  `by_depth` contains the same evidence at each observed one-based draft depth. The `prior_sum` and
  `forecast_sum` fields sum the conditional predictions on those rows. `adjusted` counts predictions
  changed by feedback. A carried window keeps the original pass's depth. Missing depths have no trials.
  The counters cover the lifetime of the owner, while every new request starts with fresh calibration.

## `STRIX_DFLASH_SPLIT_HALF`

Each program handles eight query rows, as half tiles over a clean ring. The block's own K/V rows are staged from the
pass's prepared rows and never stored in the ring. The ring therefore holds committed context only. The records are the
split-KV window form, bit for bit (host oracle). That makes this a schedule of that lever, so it carries the same tier.
It needs a windowed drafter of 4, 8 or 16 block rows and GQA group 4 or 8. It also needs no key-split workspace.
`STRIX_DFLASH_SPLIT_KV` defaults on and admits that workspace on engines that qualify, so set `STRIX_DFLASH_SPLIT_KV=0`
together with this lever. The incumbent 16-row `segment_body` is unchanged. The half-tile program is a separate body
(`half_segment_body`, `src/attn_core/split_kv_window_decode.hpp`).

## `STRIX_DFLASH_SHORTLIST_HEAD`

Proposals are scored over three sets of candidates:

- the static ids;
- the control ranges;
- a hot-rare table filled from the token stream.

The scores come from the scalar reference scorer, which is not the arithmetic of the engine's full head. The verifier
still decides every emitted token, so greedy output does not change. Proposals, their confidences and the proposal
digest can change, so acceptance can move. The row counts, control ranges and miss window are the model's drafter
policy. The adapter supplies them through `shortlist_geometry()`, `shortlist_pressure()` and `shortlist_head_table()`;
nothing is compiled in. The serve layer must also report each lane's prompt and committed ids
(`observe_prompt_tokens`, `observe_committed_tokens`). Otherwise the lane's pass holds the full head (`unfed`).

A model may declare the lever on by default (`default_on` of its `[drafter.policy.block_shortlist]`), once it has a
measured throughput gain against the full head; Qwen4-35B-A3B declares `default_on = false` and takes the lever only
on an explicit `STRIX_DFLASH_SHORTLIST_HEAD=1`. The binding
then answers the unset switch with `1` under FAST and TURBO when its rows are available
(`profile::drafter::with_shortlist_default`); `STRIX_DFLASH_SHORTLIST_HEAD=0` restores the full head, and EXACT and
the other tiers never take the default. The resident decoder's drafter (`spec::dflash::Resident`, the Inkling 2
binding) uses the table form over the target's BF16 head on HIP. It scores the lone chain pass of the command line
and of the one-lane served route through the shortlist; its batched cohort passes and the resident device round
keep the full head. On the chain route the feed is the same on both entry points. The command line reports the
prompt ids at prefill; the server's lone lane reports its whole stream before each chain start and resume
(`CohortBackend::lane_observe_stream`, forwarded by the lane binding). The drafter then reports the ids of every
round it accepts or follows. A pass whose anchor does not continue the reported stream leaves the lane unfed, so
its passes hold the full head until the stream is reported again.

An adapter may supply the plane form instead of a head table (`shortlist_plane_bind()`, `shortlist_plane_update()`,
`head_shortlist()`): it scores the candidates with its own head into the logit plane and masks every other id, and
the pass ranks the plane with the top-k of a full pass. A candidate's logit is then the adapter's full-head logit of
that id, and no head image is built. The post-mix adapter (`spec::dflash::PostMixDrafter`) binds this form over the
head it reads in place or over a head image its binding holds (`spec::dflash::DraftHead`), and feeds the head itself:
the ids it observes on the acceptance arm, the ids of every committed cycle on the speculation arm. A model's binding
may turn the lever on when the switch is unset (`PostMixDrafterBinding::shortlist_default`); an explicit `0` keeps the
full head on every pass.

## `STRIX_DFLASH_GRAPH` on the post-mix adapter

The post-mix adapter binds the drafter's solo draft-pass graph (`graph_context_rows()`, `graph_identity()`, route
`draft`) by default: unset or `STRIX_DFLASH_GRAPH=1` admits it while forward graphs are enabled
(`STRIX_SERVE_FORWARD_GRAPHS`), the rule the drafter's graph path follows on every other target.
`STRIX_DFLASH_GRAPH=0` keeps every pass eager, which is the incumbent route, and the Qwen CLI's `--no-graph` publishes
that `0`. The Qwen `--dflash` binding also keeps the eager route under `--baseline` and on a YaRN run while the switch
is unset. Drafts only: the target verifies every emitted id, so the generated ids do not depend on the switch. The
captured context tail is
padded to the drafter's block, up to the 16-row tight-row limit. Each dense form the adapter binds keeps a live row's
bits at any call height in that range: the BF16 tight rows and the rot-lut projector's short-row A8 schedule. Shortlist
passes stay eager. The rot-lut head and projector allocate their short-row input packs when they are built, so a
captured pass allocates nothing. `STRIX_DFLASH_GRAPH_TRACE=1` prints the capture count, launch count and proposal
digest.

The graph is recorded on the drafter's stream, which must be a stream of the binding's own
(`PostMixDrafterBinding::stream`): the runtime records no graph on the default stream. A binding that leaves the stream
unset keeps every pass eager and says so once at construction (`strix-dflash-graph/v1 ... reason=default-stream`). A
recording the runtime declines is not retried for its key and the pass runs eager. The first refusal of a drafter
prints `strix-dflash-graph/v1 route=... capture=refused cause=... detail="..."` with the recording step that failed
(`begin-capture`, `work-threw`, `capture-invalidated`, `end-capture`, `graph-inspection`, `instantiate`,
`input-allocation`) and the runtime's status text or the text of the call that threw.
`STRIX_DFLASH_GRAPH_TRACE=1` prints every refusal. A pass of eight or more proposals (a carried pass,
`STRIX_DFLASH_PASS_CARRY=1`) is always eager.

Taps reach the drafter's stream through one event wait per producer stream, with no device-wide
synchronization, and the failure word is read back only after a new tap. `STRIX_DFLASH_TAP_DEVICE_SYNC=1` restores the
earlier order for A/B: a device-wide completion before every commit and a readback on every health check. Neither
order changes a value.

## `STRIX_DFLASH_RAGGED_HEAD`

When a cohort pass has lanes with different proposal counts, only their live rows are packed for the head and the
top-k. Every live pick and confidence equals the uniform pass, bit for bit. Rows past a lane's count are cleared to
pick 0 and confidence 0.
