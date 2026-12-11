# Stateless two-rank greedy decode

Experimental HIP binding, off by default. The owner is rank 0. Both ranks
load the complete model. Only the owner runs the prompt, advances KV,
GDN and convolution state, chooses tokens and handles EOS. The helper
does not participate in prefill or receive a state handoff. The ordinary
drafter presets, pair prefill and replica serving policies are unchanged.

## Measure the link first

Build the host fixture and the no-model HIP benchmark with the usual test
and HIP runtime configuration. The launch-cost package includes
[the targets](../../../tools/bench/cooperative_decode/CMakeLists.txt).
Run the same benchmark on each peer with complementary `R` values.

```sh
ctest --test-dir build -R '^strix-cooperative-decode-tests$' --output-on-failure
build/strix-dist-spaced-bench --rank "$R" --transport usb4auto --warmup 20 --samples 500
```

On a 2bq layout, check that the negotiated host path actually reports two
cables and one host stream per cable. Repeat with `--transport usb4gpu` for
the admitted size router. Record the negotiated layout, route table and
actual path for every size. A host fallback is a host sample.

Each rank emits JSON lines for 4, 8, 16, 20, 32, 36, 64, 72, 128, 144,
256 and 288 KiB per direction, with requested idle times of 0, 50, 100,
250, 500 and 1000 microseconds. The two operations are simultaneous
exchange and a device-buffer echo. The latter uses rank 0's dispatch and
rank 1's return, each of the selected size. Read the owner for full RTT.
The helper's time can include waiting for the owner. The echo has no
model work and does not model an asymmetric hidden-row / candidate job.

* `actual_gap_us` measures the time from the previous host completion to
  the next producer submission. It includes timer and sampling overhead.
* `wall_us` includes the device fill, communication and completion wait.
* `gpu_exposed_us` uses events on the producer stream from after the fill
  through arrival on the receiving device. It includes host progress and
  staging visible to that stream. These percentiles measure an empty
  dependency chain. Measure residual stalls with real overlapping kernels
  separately.

The communicator checks the transfers. Each case also checks its final
payload against a rank- and iteration-dependent pattern. Keep per-rank
p50/p90/p99 receipts with device, power, kernel, IOMMU PerfOpt, topology
and binary identity outside Git.

## Opt-in pair runs

Run matching inputs and the same binary on both ranks. Use an admitted
native Q8_0 output head with BF16 input and wave8 enabled for Qwen4.
The commands below are target-only prototype arms.

```sh
build/strix-hip-decode-token MODEL.gguf $(cat prompt.ids) --generate 64 --no-mtp --coop-head-rank "$R"
build/strix-inkling2-mini-pair --checkpoint MODEL_DIR --prompt-ids @prompt.ids --generate 64 --rank "$R" --transport usb4auto --coop-head
build/strix-inkling2-mini-pair --checkpoint MODEL_DIR --prompt-ids @prompt.ids --generate 64 --rank "$R" --transport usb4auto --coop-ep2-slots
```

Qwen4 also accepts `--coop-head-rank local` for the same serial loop with
the complete head. Compare against ordinary greedy generation with the
same arithmetic too. The Qwen timer starts at the prompt's terminal head.
Inkling runs an uncut prompt including the first token and times subsequent
decode. Its single-rank control is `--placement single` without either
cooperation flag. That control copies full logits for hashing. Use it for
fidelity and match the readback and graph policy before timing. The two
Inkling flags select separate experiments. Omit the prototype flags to
restore the incumbent routes.

## Window and wire contract

The [shared operator](../../../include/strix/dist/cooperative_decode.hpp)
uses an ordered link with verified delivery. The pair hello agrees the
binary, model content, route and geometry before jobs. For vocabulary V
the owner projects [0, floor(V/2)) and the helper projects the remainder.
Inkling excludes padded vocabulary rows and applies its BF16 rounding and
softcap on both halves. Qwen checks the full bank for replacement formats
before offsetting its native rows.

1. Publish the final hidden rows to pinned storage on the producer
   stream. The request carries a 16-byte sequence, row-count and vocabulary
   header followed by the unmodified model input bytes.
2. Enqueue the local projection and shared greedy reduction asynchronously.
   The host drives the request and reply while the GPU runs. The helper
   installs the rows on its stream, launches the other half, then publishes
   one contiguous response. Each row is exactly 16 payload bytes, FP32
   value, uint32 global ID and uint64 window/row ticket. Transport framing
   is additional. Neither logits nor the owner's candidate cross the link.
3. Fence the owner stream, check every ticket, range and status, then publish
   all winners together. Equal values select the lower global ID, including
   opposite signed zeros. A non-finite sentinel or malformed result fails
   the window. Zero request rows closes the helper loop.

A busy or absent lease bypasses the link. A helper may decline a complete
window before launching. The owner reruns the full head on a decline or
lost transfer and retires a broken link. This reuses the already computed
hidden row. It never reruns a stateful token. USB4 setup failure can leave
rank 0 local. A connected pair with incompatible identities refuses the run.
Transport timeouts still bound failure recovery. Count split rows and
visits before attributing any result to a pair.

The host and HIP operators admit fixed windows of one through eight rows.
The CLI binds R1. Speculative verification, captured graphs, sampling,
score export and automatic HTTP admission are outside this binding.

## Expert slots and further overlap

Inkling R1 retains the native router and its original weights. The
[distributed adapter](../../../src/dist/cooperative_slots_hip.hpp) sorts
by the grouped combine's expert order, distributes alternating experts
4+4 and launches the shared grouped BF16 projections with deferred combine.
While the owner computes, the peer receives the layer, four expert IDs
and native input row. It returns four complete FP32 down rows. The
owner applies the inverse mapping to the original weights and executes
one native ordered combine. The residual, convolution and visit controller
remain local. A lost exchange falls back to the resident grouped dispatch.
The host planner also groups repeated expert IDs across R2/R4/R8 windows.
Native multi-row expert dispatch still needs a binding.

For a future pipelined implementation, double-buffer the staging views and
use stream events for producer readiness and consumer release. Publish the
first ready expert group while projecting the next. Run the independent
shared expert or residual preparation before the join. Keep each slot
until its ordered consumer completes. Reuse head weights across all ready
verify rows and send each window's candidates in one frame. Avoid per-row
round trips. The prototype still pays host staging, descriptor preparation
and stream waits. Measure these costs before widening admission.

Full TP2 would assign whole GDN heads and QSA/GQA groups to their owners,
gather the outputs in the original order and run the reference reductions.
A split K sum changes association and requires its own numerical gate.
Stateful TP2 also needs verified distributed commit and rollback before
it can replace either replica.

## Tail policy and qualification

Future scheduler admission occurs at a committed window boundary. Keep
balanced C8 work on replicas. At C3 assign the remaining work 2+1 and let
the free rank offer a lease as the tail drains to C1. At C1 compare the
predicted remaining single-rank time against cooperative time including
entry, exit and interference. Require a conservative positive saving and
no capacity loss. A new request revokes the next lease. Finish or discard
the current result, drain the link, then return the helper. No automatic
scheduler transition is enabled here.

EXACT is a target pending device evidence. Inspect generated code and
no-model launches first. Then compare complete IDs, candidate value bits,
per-slice logits in a diagnostic capture, ordered MoE slots and canonical
state digests against the matching single-device path. Exercise decline,
disconnect, cancellation and reacquisition. Compare interleaved one- and
two-device prefill and decode, their ratios and tail latency at C1/C3/C8,
including a same-build drafter baseline before any default change. No
throughput or numerical qualification is claimed.
