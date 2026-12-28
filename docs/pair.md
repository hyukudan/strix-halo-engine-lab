# Two Strix Halo nodes over USB4

[English](pair.md) · [Español](pair.es.md) · [Main README](../README.md)

The pair is two Strix Halo mini PCs joined by two direct USB4 cables (one 40 Gb/s and one 20 Gb/s link), driven by our
[USB4 driver series](https://github.com/hyukudan/strix-halo-usb4-driver): about 37 Gb/s per direction with both
directions busy, 18.4 µs for a 20 KB exchange. The engine's own two-rank communicator carries the per-layer exchanges;
there is no cluster manager in the inference path. Three engines run on it in Production:

| Engine | Split | Page |
|---|---|---|
| DeepSeek V4.1 Flash | expert tensor parallel decode (each node holds half of the routed experts and half of each tensor-parallel dense projection), expert parallel device prefill, DSpark, batched decode, HTTP server; optionally an RTX PRO 6000 for layers 0-21 over 1 GbE | [DeepSeek](models/deepseek-v4.1/README.md) |
| MiniMax M3.1 Flash | TP2 over USB4, exact prefill and decode, DSpark serving with automatic admission | [MiniMax](models/minimax-m3.1/README.md) |
| GLM-5.3 Flash | TP2 over USB4, exact chunked prefill, exact MTP self-speculation | [GLM](models/glm-5.3/README.md) |

Qwen does not split one request across the nodes (measured and rejected, X-021 in the
[decision register](decisions/decision-register.md#measured-and-rejected)); it runs one complete replica per node
behind the [TensorMeld](https://github.com/hyukudan/tensormeld) router (see the [Qwen page](models/qwen3.8/README.md)).

## How DeepSeek runs on two nodes

**DeepSeek on two nodes.** Each node holds half of the routed experts and half of each tensor-parallel dense
projection. Per layer, the two GPUs exchange small partial results over USB4 (four host streams over the two cables);
the prompt is read expert parallel, and the attention state is split between the nodes.

```mermaid
flowchart LR
    subgraph N0["Node 0 (rank 0)"]
      A0["Attention + dense half"] --> E0["Experts, half"]
    end
    subgraph N1["Node 1 (rank 1)"]
      A1["Attention + dense half"] --> E1["Experts, half"]
    end
    N0 <-- "USB4: partial results, every layer" --> N1
    R["Optional RTX PRO:<br/>layers 0-21 or the prompt"] -. "1 GbE: one hidden state per step" .-> N0
```

## What the pair needs

Two Strix Halo nodes with 128 GB each, two direct USB4 cables, the USB4 driver series, and for MiniMax and GLM the
trellis library; the full requirement table is in [getting started](getting-started/README.md#what-you-need).
Configure and build both ranks identically, run the same profile on both ranks, and give both the same assets.
For DeepSeek, [`scripts/pair/ds41-pair`](pair-setup.md) does all of this from a fresh checkout: preflight, driver,
build, verified weights, launch and an exact smoke test.

### USB4 kernel support

| Running kernel and stream driver | Pair transport |
|---|---|
| Stock distribution kernel with `thunderbolt_stream`, including the reported Linux 7.2.15 build | Host USB4 streams when `gpu_direct` is absent. `ds41-pair driver` uses the installed module and sets up the stream layout. |
| Linux 7.3-rc5 with the pinned USB4 driver series and `CONFIG_USB4_GPU_STREAM=y` | Each stream exposes `gpu_direct`. It defaults to `0` (host). Enable GPU-direct on matching data channels on both nodes and retain host control channels. |
| Stock distribution kernel with compatible headers and the [USB4 DKMS module set](usb4-dkms.md) | The same optional `gpu_direct` attribute when the replacement modules build and load successfully. |

The pinned series (commit `4668b95451cd` of the USB4 driver series linked above, `DRIVER_COMMIT` in `scripts/pair/ds41-pair`)
adds the GPU-direct extension out of tree. There is no minimum mainline version to select for this attribute.
Run `ds41-pair check` (also `doctor`) on each node after stream setup to see which existing channels expose it and
how many have it enabled. Use the same layout on both ranks. A kernel without `thunderbolt_stream` needs the
module set or the patched kernel before it can create USB4 stream devices.

If the pair runs its host collectives over `thunderbolt_net` interfaces instead of the stream devices,
`ds41-pair check` also reports each `thunderbolt*` interface: receive errors above 0.1% of received frames are
a WARN (a marginal cable or retimer), and a neighbour that resolves over ARP but returns no echo replies is a
FAIL. That one-way-dead state was reported after a rank crash in #1437; engine restarts, restarting the stream
service and `ip link down/up` did not recover it there, rebooting both nodes or re-seating both cables did.
Run `check` on both nodes before a start, because only the node whose replies are lost sees the failure.
`check --no-peer` skips the echo probe.

Kernel/IOMMU settings belong to the machine owner. Keep USB4 controllers translated; never disable
IOMMU for speed. Record the running kernel and `amdgpu.iommu_perfopt` in timing receipts and compare
PerfOpt on/off only on the same kernel.

## Launch, orchestration and measurement

- Launch commands per engine: [DeepSeek pair](models/deepseek-v4.1/README.md#deepseek-pair),
  [MiniMax pair](models/minimax-m3.1/README.md#minimax-pair), [GLM pair](models/glm-5.3/README.md#glm-pair).
- Pair orchestration and teardown for benchmarks: [reproduce](reproduce.md#pair-orchestration-and-teardown).
- Measured link figures: [performance, the USB4 link](performance.md#the-usb4-link).
- Transport internals: [two-rank communicator](engine/transport/communicator.md),
  [direct GPU transport over USB4](architecture/16-direct-gpu-transport.md),
  [multi-node and USB4 architecture](architecture/12-multi-node-and-usb4.md),
  [USB4 controller recovery](engine/transport/usb4-controller-recovery.md),
  [RoCE v2 RDMA host transport](engine/transport/communicator.md#roce-v2-rdma-host-transport) (`rdma-listen` / `rdma-connect`).
- Layer-pipeline seam wire format: `include/strix/pair/layer_pipeline.hpp` provides an exact BF16 seam
  (`SeamFormat::bf16_exact`, `STRIX_PAIR_SEAM_BF16`, fail-closed on non-BF16 FP32 words); Hy4 enables
  it by default via `STRIX_HY4_SEAM_BF16=1` (`49,152 → 24,576 B/row`, `=0` restores FP32).
- DeepSeek transport and prefill exchange defaults: [production defaults](models/deepseek-v4.1/production-defaults.md),
  [long contexts on two nodes](models/deepseek-v4.1/long-context.md).

## Prompt-state hand-off: one copy per owner

When a prefill host hands a prompt's state to the pair, every family declares its state pieces once
(`include/strix/pair/state_decls.hpp`: per-rank slices, shared bytes, stage-owned layers, replicated metadata) and the
shared planner (`include/strix/pair/state_owners.hpp`) decides what crosses which link: shared pieces go once to rank 0,
which relays them to rank 1 over the pair link with a hash check (`include/strix/pair/state_relay.hpp`). The prefill
host's NIC is shared by both destinations, so a second copy costs its full wire time. At 32K on 1 GbE (measured with
`scripts/bench/handoff/owners_probe.py`, ABAB, warm): GLM DSA once 12.38 -> 6.90 s (default), MiniMax index keys once
5,033 -> 4,530 MB (`--ik-once` on the producer, opt-in; 8K 11.14 -> 10.04 s). The planner's prefix-first mode
(`STRIX_HANDOFF_PREFIX_FIRST`, off) ships only the rows the ranks do not already hold, once a family has the
prompt-length row invariance receipt. Switches: `STRIX_HANDOFF_SHARED_ONCE` / the family's flag, recorded by
`--print-effective-config`.

Planner times are optimistic wire bounds assuming perfect host/relay overlap; GLM currently stages the host payload
before relaying. They are not completion latency or native model/state qualification. Live family transfer layouts
are not yet driven by the declarations, and prefix transfer is unbound; no shipped family declares row invariance.
DS41's declaration estimates tensor/token capacity; `ds41_serialized_bytes` uses the actual vectors and serializer
layout for traffic, including framing and short or absent top-k data.

### Heterogeneous and multi-device state contract

Each `state::Piece` (`include/strix/pair/state_owners.hpp`) carries optional wire-compatibility metadata:

- `dtype` (`state::Dtype`, default `unspecified`) — wire element type (`f32`, `bf16`, `f16`, `fp8_e4m3`, `fp8_block`, `fp4_block`, `i8`, `i4`, `u32`, `raw_bytes`)
- `layout` (`state::Layout`, default `unspecified`) — wire memory layout (`row_major`, `head_major`, `paged`, `planar`, `interleaved`)
- `numeric_identity` (`uint64_t`, default `0` = unspecified) — non-zero values bind producer and consumer numeric identity

In `include/strix/pair/prefill_decode.hpp`, `Plan` and `check_family_compatibility()` support any `world >= 1`.
`check_piece_compatibility()` and `check_family_compatibility()` negotiate sender and receiver declarations
fail-closed: both sides leaving `dtype`, `layout`, or `numeric_identity` unspecified remains backward-compatible,
while any mismatch in `world`, piece count, `bytes`, `dtype`, `layout`, or `numeric_identity` (including specified vs
unspecified) fails closed with a diagnostic reason.

## More than two nodes

The host planners take any number of ranks. `strix/pair/split_plan.hpp` prices a line of N layer stages
(`layers_chain`: the cuts that minimise the slowest stage), a tensor split whose joins cost one exchange per
round of the link graph (`Costs::join_rounds`, `join_relay`), and a line of groups that each divide their own
layers (`grouped`). `strix/pair/planner.hpp` accepts a unit list (`Request::units`) and
`strix/pair/partition.hpp` turns one declared model (`partition::Spec`) and one declared cluster into the
partition per phase: layer ranges per rank, the ranks that divide a layer, the head and drafter rank and the
state owner, with one prediction line to compare with a receipt. The backend-neutral `strix/stage-v1` wire
contract (`include/strix/pair/stage_wire.hpp`) defines stage hand-off framing, and `include/strix/pair/expert_dispatch.hpp`
generalizes expert-parallel dispatch to N ranks (up to `kMaxEpRanks = 8`). Two ranks keep every estimate, hash and
receipt line bit for bit. These are host predictions: the transports, the collectives and every engine binder
still run two ranks, so no launcher selects a form over more than two nodes yet. For Hy4, `strix-hy4-rank`
exposes `--stage-world W` (`world=3` local stage-map emulation via `prime_stages_local` in
`src/hy4/hip/hy4_hip_prime.hpp`; TP3 remains disallowed), and TP2 serving supports opt-in
`STRIX_HY4_TP_DEVICE_EXCHANGE=1` with `--transport usb4gpu` reporting the real `gather_route`.
