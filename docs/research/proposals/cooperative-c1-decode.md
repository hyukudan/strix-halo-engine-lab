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

### Asymmetric overlap

Run each command with complementary ranks. Set `--idle-spin-us N` to
control how long the owner progress thread polls for another submission.

```sh
build/strix-dist-spaced-bench --rank "$R" --transport usb4auto --mode asymmetric-overlap --warmup 20 --samples 500
build/strix-dist-spaced-bench --rank "$R" --transport usb4gpu --mode asymmetric-overlap --warmup 20 --samples 500
```

The owner reports p50/p90/p99 for each dispatch and reply size. Both GPUs
run a synthetic delay of 50, 100, 200, 400 or 800 microseconds. The owner
starts its delay after packing. The helper starts after receipt.
`uncovered_link_us` spans the end of owner compute through reply acquire,
including outstanding helper work. `gpu_total_us` starts before packing.
`gpu_exposed_us` gives the same total with both delays disabled. Compare
the directional payload paths and layout in each record. The control
header uses checked host delivery. Data uses negotiated one-way device
exchange within its capacity and checked host streams otherwise. Cable
selection follows the transport. No measured size crossover is assumed.

## Opt-in pair runs

Run matching inputs and the same binary on both ranks. Use an admitted
native Q8_0 output head with BF16 input and wave8 enabled for Qwen4.
The commands below are target-only prototype arms.

```sh
build/strix-hip-decode-token MODEL.gguf $(cat prompt.ids) --generate 64 --no-mtp --coop-head-rank "$R"
build/strix-inkling2-mini-pair --checkpoint MODEL_DIR --prompt-ids @prompt.ids --generate 64 --rank "$R" --transport usb4auto --coop-head
build/strix-inkling2-mini-pair --checkpoint MODEL_DIR --prompt-ids @prompt.ids --generate 64 --rank "$R" --transport usb4auto --coop-ep2-slots
```

Both pair bindings accept `--transport usb4auto|usb4gpu`.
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

1. Reserve one of four 64-byte-aligned coherent slots. The HIP producer
   publishes a 32-byte header and active hidden rows with a system release.
   The header identifies the ticket, vocabulary, active rows and payload
   lengths. The host fixture uses its own 16-byte request header.
2. An event after the hidden rows become available lets the packing
   stream and owner projection proceed independently. A progress thread
   drives the transfer. The helper reads the mapped input directly.
   Native Q8_0 and softcapped BF16 greedy projections emit block partials
   without materializing full scores. Each response row carries an FP32
   value, uint32 global ID and uint64 window/row ticket.
3. The owner stream waits on the reply ticket. At terminal token readout,
   check the whole window before publishing any winner. Equal values
   select the lower global ID and preserve its bits, including opposite
   signed zeros. A non-finite sentinel or malformed result fails the
   window. A zero-row request closes the helper loop.

A busy or absent lease bypasses the link. A helper may decline a complete
window before launching. The owner reruns the full head on a decline or
lost transfer and retires a broken link. This reuses the already computed
hidden row. It never reruns a stateful token. USB4 setup failure can leave
rank 0 local. A connected pair with incompatible identities refuses the run.
Transport timeouts still bound failure recovery. Count split rows and
visits before attributing any result to a pair.

The host and HIP operators accept one through sixteen active rows per
window within the capacity allocated at startup. The CLI binds R1.
Speculative verification, captured graphs, sampling, score export and
automatic HTTP admission are outside this binding.

## Expert slots

The [distributed adapter](../../../src/dist/cooperative_slots_hip.hpp)
retains the native router and grouped BF16 projections. A single GPU
block groups assignments in expert order across all active rows. Repeated
experts stay on one rank. The planner accounts for extra owner work in
units of expert bytes. It builds local descriptors and publishes the
peer's assignments and BF16 token image before local projection. The
owner stream acquires the reply before combining. If the link drops,
outstanding peer work can replay locally from the staged request.
Later visits bypass the failed channel.

* `--coop-wire exact_slots` is the default with `--coop-ep2-slots`. The
  helper sends every assigned FP32 down row. The owner runs the native
  ordered combine with the original routing weights.
* `--coop-wire fast_bf16_reduce` explicitly requests a draft FAST wire.
  The helper rounds its weighted partial sum to BF16 per token. This
  changes association and requires its own fidelity and speed gates.
  No profile enables it automatically. Both ranks must agree on the wire.

Startup measures round-trip link cost. The width gate compares a single
device with both ranks including the link tail. Its initial compute
estimate uses declared or device-profile memory rates and predicted
unique experts. Missing rates or insufficient predicted savings leave
the visit local. The host fixtures exercise variable windows, signed
zero, busy and lost peers, stale replies, ownership and admission.
Native qualification still requires generated-code inspection, link
measurements and same-build token, logit and state comparisons. Measure
each width before claiming a crossover or enabling a default.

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
