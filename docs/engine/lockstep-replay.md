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
