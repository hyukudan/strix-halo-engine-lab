# Two-rank lockstep replay

This is an experimental execution route for a single request. A binding supplies a
stream, the ordered stage program, resident operands and a bounded row count. The
ordinary single-device schedule stays available. A supported graph shape or a
matching synthetic fixture alone does not qualify a serving default.

## Graph and transport lifetime

[LockstepLink and LockstepGraph](../../include/strix/dist/lockstep_link_hip.hpp)
share a sequence cursor for all exchanges on the stream. Each caller stages new
input values before replay. A cached program owns fixed addresses and policies.
Changing either requires a different program key or retiring the cache. Forward
programs, proposal heads and draft blocks share the link, with separate caches.
Rewinding a request can reuse a graph only while its owners stay alive.

The [pair graph cache](../../include/strix/serve/pair_forward_graph.hpp) selects
the executable for the program, row count, message count and starting ring
phase. The four phases come from the transport replay ring. Recording describes
each message without advancing the live cursor. At launch the ring assigns an
epoch and sequence base, the device acquires them in stream order, and the head
tickets use the rebased sequence. A replay counts all its logical visits once.
The worker preposts the next recorded payload size, including a change from
expert slots to a short candidate list. A producer may schedule independent
work between publication and the receive wait. That work cannot touch the wire
buffers or recursively use the link.

Direct replay uses uncached device TX and RX arenas on a release-fenced channel.
A recorded scatter has no producer event to query, so a link with cached arenas
refuses replay. Eager exchanges on the same link keep the producer event. A
link that splits payloads between Channel and the Direct rings
(`STRIX_DIST_LOCKSTEP_CHANNEL_BYTES`) also refuses replay.
Reusing a slot requires completion of the previous consumer and retirement of
the corresponding I/O. Epoch completion retains graph resources until it is
safe to retire them. Channel replay uses the same phase contract with mapped
receive storage. A capture refusal, deadline, malformed payload or failed peer
agreement fails the pair. A rank cannot retry a partially submitted round
unilaterally.

The optional control pulse sends a separate, small, sequenced duplex transfer
during direct replay. Both ranks agree on the interval first. It stops before
host control traffic and at quiescence. It carries no tokens or model data. The
default interval is zero. Measure exposed time, payload traffic, pulse count,
power and full request time together when evaluating a nonzero interval.

## Arithmetic and ownership

* `exact_slots@1` assigns whole experts to balance a window. The receiver
  reconstructs the native per-row slot order before weighting. A combine that
  already rounds each dot to BF16 can use the compact image at that rounding
  boundary. Other combines must preserve the FP32 dots.
* `fast_fp32_reduce@2` and `fast_bf16_reduce@2` assign the lower half of
  each row's sorted expert ids to rank zero. Both ranks coalesce their own
  assignments by expert. The reduction of an earlier row is independent of
  later speculative proposals. Rank-local sums are exchanged as FP32 or BF16
  and added in rank order. These experimental FAST wires change the reduction
  order. Agreement of the two ranks does not qualify a FAST wire against EXACT.
  The original window-balanced reductions use the distinct `@1` identities.
* A split greedy head exchanges a candidate and a ticket for each row, then
  selects by score and global token id on both devices. A block proposal
  selector that reranks K candidates instead exchanges the local top K and
  merges them in the same order as the unsplit tournament. Each rank runs the
  selector and has its own tap and history planes. The optional draft trunk
  policy splits feed-forward columns or both attention and feed-forward
  columns. Joins preserve the original rounding boundaries.
* [Hybrid columns](../../include/strix/dist/lockstep_hybrid.hpp) split
  independent heads or projection outputs. Exact joins concatenate complete
  dots, including interleaved bands. A partial-K sum changes the arithmetic
  contract and requires a separate numerical identity. Each rank must retain
  its owned KV and recurrent state through verification, partial acceptance
  and the final padded window. Padding cannot be committed as a proposal.

## Projection scheduling

`STRIX_HC_ROWS_PER_WAVE` selects 1 or 2 rows per wave in the ordered
Q8_0 hyper-connection projection when the row count is divisible by the group
size. Zero keeps the incumbent schedule. The mapping retains the sequential
accumulation within each output. It does not divide the feature reduction.
Restart both processes for a controlled comparison.

## Qualification

The [native replay fixture](../../tests/hip_lockstep_replay_tests.hip)
checks variable payloads, phase reuse, greedy ties, proposal selection, routed
outputs, joins and injected divergence. The [spaced benchmark](../../tools/bench/cooperative_decode/dist_spaced.cpp)
can exercise eager, recorded and back-to-back transfers over the same links.
Qualify a binding on the intended machines with a matched one-device control,
both ranks' full tokens and state evidence, recorded graph and exchange counts,
zero divergence and prepost misses, and repeated warm decode and prefill times.

## Inkling2-Mini binding

Use the packed decode path of `strix-inkling2-mini-pair` on both ranks with
the same checkpoint, prompt, context, generation count and numerical options.
For the paired path select `--placement pair --lockstep-ep2 --rank R` and
`--transport usb4gpu` or `--transport usb4auto`. The control uses
`--placement single`. Set `--pair-graph` on both paths to compare replay.
Omit it to keep eager pair execution.

* `--lockstep-wire exact_slots` preserves global slot order.
  `--lockstep-rounded-slots` applies only at the existing BF16 dot boundary.
  `--lockstep-balance` selects whole-expert cuts by tile count.
  `--lockstep-row-cuts` is for reduced wires and keeps the owner of an
  earlier row independent of future proposals.
* `--attention-tp q|qkv` splits projections. The `heads` form partitions
  attention work. `--attention-output` distributes output columns and
  `--attention-rounded` packs at a BF16 boundary. The `sum` form splits the
  output reduction and requires a reduced wire.
* For block proposals supply `--dflash DIR` to both ranks, then select
  `--parallel-draft` with paired graphs. `--ordered-draft` selects the same
  projection order on single and paired runs. `--lockstep-draft-tp off|ffn|all`
  controls trunk partitioning separately from head partitioning.
* The `inkling-lockstep-v1` line reports per-pass visits, head exchanges,
  captures, launches, generated IDs and state digest. Compare corresponding
  passes, including accepted counts and round counts.

## Qwen4 sparse binding

The standalone greedy decoder accepts `--lockstep-rank local|0|1`.
Use `local` for the one-device control. On physical peers set
`--lockstep-transport usb4gpu|usb4auto`, supply identical prompt IDs and
use the same admitted checkpoint and drafter assets. This path requires a
fresh request. It excludes sampling, serving, restored sessions and custom
rotary policies. Use `--lockstep-repeat N` to repeat generation with the
loaded weights.

* With `--no-mtp`, use `--execution-mode graph --residency copy` with the
  four graph memory ceilings. On an eligible Qwen4 prompt, each rank runs
  the one-device tiled prefill and its native suffix. Both ranks agree on
  the prompt plan and the pending greedy token. The graph continues from
  that token with the committed KV, recurrence and position history. The
  prompt uses the mapped PLE table and the graph uses its resident copy.
  `STRIX_KNOWN_PREFIX_WINDOW=0` keeps the serial graph prompt. Inspect
  `lockstep_prompt` and `lockstep_decode` in `--print-effective-config`.
  The tiled generation receipt counts prefill windows and serial tail rows.
* EXACT, FAST and TURBO require a compatible executor. Target-only graph
  decode requires BF16 KV and floating-point wave rows. MTP requires a
  complete prefix window and expert union. FAST and TURBO may also use
  Q4_K A8 gate/up with floating-point down. Split down and tile balancing
  still require the floating-point union. Compare a prompt against the
  same tier, tile schedule and arithmetic on one device.
* Paired adaptive MTP chooses verify widths independently of local timings
  and persisted cost tables. The peers check the admitted widths at setup
  and exchange the position, physical width and active count before each
  adaptive window. A mismatch stops the run before the first variable-size
  receive. The local control keeps its ordinary timing policy.
* For native MTP, add `--parallel-draft` on both ranks to split a compact
  Q8_0 or Q4_0 greedy head at selector block boundaries. The existing
  `--lockstep-mtp-head` spelling also selects this path. Both ranks agree
  on the ordered vocabulary and projection storage, then fold the same
  block partials at each depth. Adaptive cuts use the merged probability
  on the host. Full heads, IU4, runner-up logit copies and vocabularies
  with fewer than two selector blocks are unsupported.
* `--lockstep-draft-tp off` keeps native draft projections replicated.
  `ffn` splits routed gate/up work by slot, replicates the shared slot,
  exchanges FP32 activations and splits complete down output dots.
  `all` also splits Q/K/V and attention output dots. FP32 joins precede
  normalization and KV publication. BF16 outputs cross as stored bits.
  Either split enables the parallel head and requires the one-token draft
  kernels. The separate `--mtp-draft-exact` teacher override supports only
  head splitting. Target `--profile exact` remains available for all modes.
* Block verification retains the admitted DFlash2 bundle and fixed width.
  Both ranks already exchange ranked candidates on that route. The same
  draft TP switch selects its block projections.
* Native draft TP is opt-in pending device qualification. For each mode,
  compare complete greedy IDs and logit witnesses with the same-build
  local EXACT control. Check matching `mtp_head_graphs` and `draft_joins`
  across peers and require `divergence_traps=0`.
* Each selector packet carries a stamp: rows, depth, exchange and
  vocabulary hash (protocol), plus a digest of the rank's draft head input
  row. A protocol mismatch fails the step ("MTP draft selector packets
  differ between ranks") and counts in `divergence_traps`. A digest-only
  mismatch means the replicated draft trunks disagree in some bit. Both
  ranks still fold the same exchanged partials, so the proposal is
  identical on both and the target verifies it. Such steps are counted in
  `mtp_head_hidden_drift` and do not fail. A nonzero count with the
  replicated trunk locates a trunk divergence worth tracing; it never
  changes emitted tokens.
* `--lockstep-tp` partitions recurrent and indexed attention heads within
  the all-visible indexer budget. The native output projection consumes
  reassembled heads. [The head plan](../../include/strix/dist/lockstep_head_tp.hpp)
  gives each rank whole QSA heads with their KV group and whole GDN key
  heads with every value head that reads them. It refuses other geometries.
  The prompt, generation and final verify window must fit in the indexer
  budget. TP is off by default; without it both ranks run every attention
  and recurrent head and only the experts are split.
  `--lockstep-output-columns` splits complete output dots with a second join. `--lockstep-output-sum` changes the reduction and
  requires a reduced wire. `--lockstep-down-tp` distributes expert down
  columns after activation exchange and requires exact slots.
* Use `--lockstep-logits` for one diagnostic pass. It retains head inputs
  in stream order, then projects and hashes the FP32 vocabulary for each
  retained row outside the generation loop. Compare every ordinal and
  digest, including padded verification rows. This diagnostic is separate
  from throughput measurement.
* A paired target always splits its greedy LM head: rank 0 projects the
  lower `floor(V/2)` vocabulary ids, rank 1 the rest, for the serial step
  and every R2/R4/R8 verify window. Each row exchanges one candidate and
  ticket; both ranks select by score, then by the lower global id.
  `--lockstep-head` states this explicitly (the Inkling2 spelling) and does
  not change the plan or the handshake. `--print-effective-config` reports
  `lockstep_head` (`split_greedy@1`) and `lockstep_wire_identity`.
* `--lockstep-wire exact_slots` is the default on every tier.
  `--profile exact` refuses `fast_fp32_reduce` and `fast_bf16_reduce`,
  because they reorder the routed expert sum. FAST and TURBO admit them
  explicitly. At the Qwen4 geometry (width 2048, top-8) one routed
  exchange carries 32,832 bytes (R1) or 294,976 bytes (R8) with exact slots,
  8,192 or 65,536 with `fast_fp32_reduce`, and 4,096 or 32,768 with
  `fast_bf16_reduce`. A reduced wire stays opt-in until it passes the FAST
  quality gate against the exact path and shows a measured pair gain.
* The decoder also accepts the paired-drafter spellings. `--pair-graph`
  confirms replay, which is the default, and conflicts with `--lockstep-eager`.
  `--attention-tp heads` equals `--lockstep-tp`. `--attention-tp sum`
  adds `--lockstep-output-sum`. `--attention-output` equals
  `--lockstep-output-columns`. `--lockstep-row-cuts` states the `@2`
  identity. The routed union splits every reduced wire by row, so it
  refuses exact slots and unpaired ranks. `q` and `qkv` projection splits
  are not bound. `lockstep_wire_identity` in `--print-effective-config`
  and `wire_identity` in the receipt report the resolved identity.
* Read the cumulative `lockstep-target-v1` counters on both ranks.
