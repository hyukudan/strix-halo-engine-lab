# MiniMax M3.1 Flash on the USB4 pair

[English](README.md) · [Español](README.es.md) · [Main README](../../../README.md)

MiniMax M3.1 Flash, EXL3 trellis weights at 3.06 bpw, on two Strix Halo nodes (TP2 over USB4): exact prefill and
decode, DSpark serving with automatic admission, MSA prefill mode 10, deadline-based and nested serving. Production;
the eight-text quality gate passed. This page keeps every published measurement with its build and conditions and the
launch command. How the tables are read and what "exact" covers: [methodology](../../methodology.md). Build
instructions (trellis library included): [getting started](../../getting-started/README.md); the pair itself:
[two nodes over USB4](../../pair.md).

## Tier defaults

EXACT keeps the production decode, prefill and exchange schedules, including grouped
host prefill. The server enables structural DSpark auto admission with a compatible
draft asset and room to draft. Prompt lookup is on for eligible requests and can propose
copy continuations without a DSpark asset. The shared lane speculator schedules proposals
under the pair's active-request and verification-row limits. Use `STRIX_MM_SERVE_DSPARK=0` or
`STRIX_MM_LOOKUP=0` to disable the corresponding policy.

FAST (the model preset) adds the admitted `mm-fast-pf-v2` bundle, one-term BF16 MSA
flash on the configured layer set, the WMMA router, and default `bf16` TP2 decode and
(when PFX is eligible) prefill wires. TURBO inherits the FAST bundle and defaults both
TP2 wires to `i8b64` (`STRIX_TP2_WIRE_INT8=0` drops them back to `bf16`; explicit
`STRIX_MM_DECODE_WIRE_BF16=0` / `f32` restores FP32).
Transient IU4 prefill and the wider MSA layer set remain explicit candidates.
See [grouped prefill](../../minimax-grouped-prefill.md) for the prompt scheduler and
[USB4 integrity](../../coord/transport-routing.md#usb4-stream-integrity) for host streams.

Draft opt-in FAST_I4 (`STRIX_MMX_MODEL_FORMAT=fast_i4`): INT4 is produced per layer during prefill
in two reusable buffers; memory +3.6 GiB; context never shrinks; decode unchanged. EXL3 weights stay
resident for every decode layer and MTP row. `STRIX_MMX_FAST_I4_SCOPE=all|gate_up` selects INT4 for
all expert projections (default) or gate/up only. By default INT4 runs in MoE layers 38-59 and layers 3-37 stay on
EXL3 (`STRIX_MMX_FAST_I4_EXL3_LAYERS`, `none` = every layer), and prompts under 4096 rows prefill on EXL3
(`STRIX_MMX_FAST_I4_MIN_ROWS`): 2K KL 0.0139, top-1 agreement 96.5 %, dNLL +0.006 against the exact format on four
chat prompts. Serial conversion is the default;
`STRIX_MMX_FAST_I4_PREFETCH=1` enables event-ordered prefetch (same bits; measured neutral at 8K, so serial stays the default).
This is a lossy numerical identity awaiting native timing and model quality gates; it does not
inherit the exact production path's qualification. With scope `all` the fused INT4 MoE chain runs once
per 4096-row chunk by default (`STRIX_MOE_I4_CHAIN=0` selects the unfused calls, same bits): 8K prefill
12.12 s versus 12.34 s unfused (-1.7 %, both orders); 32K 55.23 s versus 55.74 s (-0.9 %, six pairs, both orders); anchors equal,
ranks agree. [Implementation contract](../../minimax-grouped-prefill.md#draft-fast_i4).

<a id="minimax-pair"></a>

## Run

**Weights:** [hyukudan/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw-mirror](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw-mirror) (mirror of
`Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw`, used as published; our EXL3 4-bit draft packs under
`minimax-drafts/`) and [hyukudan/MiniMax-M3.1-Flash-DFlash2-mirror](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-DFlash2-mirror) (draft source). Files and revisions:
[reproduce](../../reproduce.md#models-and-provenance).

Run once per node with `R` set to 0 or 1 and matching EXL3 assets:

```sh
./build/strix-minimax-rank MODEL_DIR R usb4-auto OUTPUT_DIR
```

The [resolver](../../../src/minimax/engine/mm_defaults.cpp) enables the production decode/prefill/exchange set,
including MSA prefill mode 10 (in-block chunk loop with LDS-staged block list and partials, no global partials;
`STRIX_MM_PF_MSA_REWORK=8` restores the previous mode, valid values 0..10). `STRIX_MM_PF_MSA_FLASH=1` is the one-term BF16 FAST path. Explicit `2` uses two-term operands. This switch runs the prefill MSA attention of layers 40-59 on the shared WMMA key-split flash core
(`STRIX_MM_PF_MSA_FLASH_LAYERS` selects the layers; see
[mm-pf-msa-flash](../../optimizations.md#mm-pf-msa-flash) for the quality gate per layer set). `strix-minimax-serve` uses structural DSpark auto admission with compatible
local assets; eligible uncontended requests may draft, while competing/grouped or unsupported requests
stay plain. See [admission and qualification](../../engine/serving/dspark-auto-qualification.md).
A named session request that does not fit the context returns HTTP 400 `context_length_exceeded` (the
session stays parked); generation stops at the end of the context with finish reason `length`. See
[session cache](../../minimax/session-cache.md).
Conversation sessions are on by default on the two-node serve route: a request with a `session` id parks its
state in host RAM right after the reply and resumes from it on the next turn (turn 2 of a 6,989-token
conversation, 6,989-token prompt all restored: whole reply 3.84–5.16 s instead of 15.20–16.16 s, of which the
plain prefill is 12.51–13.46 s, 519–559 tok/s; identical output).
Save and resume hash each checkpoint section once, in parallel: the turn-2 session reply takes 2.78 s instead
of 4.66 s (median, −40.7 %, 95 % CI −42.0 to −39.5 %, 20 paired runs, identical output and checkpoint bytes).
Budget min(8 GiB, 25 % of the memory free after the model load), at most 8 parked sessions; the disk tier is
opt-in (`--session-disk on` / `STRIX_SESSION_DISK=1`). Turn off with `--session-cache off` /
`STRIX_SESSION_CACHE=0` or the baseline switches. Named requests decode without the DSpark drafter (keeps
grouped prefill; ids are the same); `STRIX_MM_SESSION_DRAFT=1` restores it.

Index projection weights are loaded by route. The load keeps only the layouts that the resolved
`STRIX_MM_INDEX_PROJ` (`attn` default, `tiled`, `off`) and `STRIX_MM_INDEX_DECODE` (default 1) route uses for
decode/verify (1–8 rows) and prompt (more than 8 rows): the default `attn` route loads the packed layout only;
`tiled` loads the FP16 block (decode, with `STRIX_MM_INDEX_DECODE=1`) and FP16 transposed layouts; `off` loads the
FP32 transposed layout. Prefill and decode outputs are bitwise identical to loading every layout. On the packed
layout, prompt rows run the slab kernel (scalar activation operands, the FP16 weight stage widened once in LDS):
the same bits as the previous tiled kernel in 0.67-0.70x its time per call (unit bench, 1024-8192 rows). The other
routes still work: set both variables before the engine loads. Selecting a route whose layout was not loaded is
refused with an error that asks for a reload; a layout set that does not fit in device memory fails the load.

The USB4 capability bits are all on when `STRIX_MM_USB4_CAPS` is unset on a negotiated USB4 transport
(`usb4-auto`, `usb4gpu`), the pairing the other pair engines open. The variable takes a comma list of
`streams`, `joint`, `ready`, `deferred-crc`, `chunks`, `crc-overlap`, `gpu-lean` (stream table, joint
calibration, staged readiness, deferred CRC, host chunk default, host CRC overlap default, GPU queue lean) and then
selects exactly those names. `none`, an empty value or `STRIX_MM_BASELINE=1` keep the previous capability-free
pairing. The bits organize the transport and change no arithmetic; pair timing of the full mask is pending. The selection travels in the CRC-covered pairing hello/plan version field, with
no extra frame or byte; both ranks must set the same list or pairing is refused, unknown or empty names are
refused, and the variable requires a USB4 transport. It applies to `strix-minimax-rank` and the serve path. With
`STRIX_XPORT_TIMED_WAIT=1`, host waits print `xport host_wait owner=... wait=... class=... calls=... ns=...` on
stderr. Unset or any value other than `1` leaves timed host-wait reporting off; exactly `1` enables it.
The prefill exchange counter formerly named `exposed_wait` is now `reuse_dependencies`: it counts
buffer-reuse event edges, not elapsed time.

### Launch bounds and serving state

`STRIX_MMX_MOE_TIGHT_GRID=1` remains the default. Set it to `0` for the
full decode grid. The experimental value `2` also skips the final standalone
gate/up slot when its shared contribution is complete. It bounds EXL3
prefill queues only when the admitted gate, up and down projections each
use one K chain. Adaptive order, the combined decode pipeline and down
launches keep their previous bounds. A single-slot engine omits the
multi-slot workspace while retaining scratch for long prompts.

The cohort reuses whole prefill chunks and leaves at least one prompt token
to process. Grouped prompts record a separate prefill frontier for each
slot. A matching reply cannot extend that frontier. Both ranks check the
original prompt's precision regime. The v2 state identity includes both
producers, loaded weights, executable, tokenizer, numerical policy and
layout. Older images require a cold prefill. Use matching builds on both
ranks and set `STRIX_MM_SERVE_PREFIX=0` to disable reuse.

The default snapshot limit is 4 GiB per rank. `STRIX_SESSION_RAM_BYTES`
sets the requested byte limit, with zero disabling host snapshots. When
both it and the session CLI budget are set, the smaller limit applies.
Each rank caps retention at one quarter
of available host memory and half the memory above the host floor. The
pair takes the smaller limit. Named turns reserve their actual row
payload plus metadata before capture.

Both serving routes use coupled sampling when the pair agrees to sample.
The private lead admits temperature, top-p, top-k, minimum probability and
a seed under this agreement. Named sessions remain greedy. Startup refuses explicit rejection
sampling and forced rejection. A sampled draft window publishes only the
rows committed by the verifier. Both ranks finish that decision before
the next forward reuses the tap buffer.

Host tests cover launch geometry, cache admission, paired replay and
seeded token equality on synthetic rows. Native logits, KV and drafter
state comparisons and workload timings remain pending.

<a id="how-fast"></a>

## Measured results

### Strix Halo decode

These Strix Halo measurements use Radeon 8060S graphics, 128 GB per node and factory power limits.

Measured on `697e0a9296`, 2026-11-30. FAST with default settings. One HTTP request (C1), up to 256 greedy
output tokens, after warm-up. Decode rates exclude time to first token (TTFT). Each triplet follows the
listed prompt lengths.

| Model | Hardware | Content | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| MiniMax M3.1 Flash | USB4 pair | Code | DSpark | 1,879 / 6,281 / 20,385 | 28.1 / 29.3 / 24.1 | 26.9 / 29.0 / — |
| MiniMax M3.1 Flash | USB4 pair | Prose | DSpark | 1,877 / 6,294 / 23,731 | 39.0 / 27.2 / 26.1 | 28.0 / 27.2 / — |
| MiniMax M3.1 Flash | USB4 pair | Chat | DSpark | 1,852 / 6,635 / 24,360 | 27.7 / 23.2 / 22.3 | 25.6 / 23.3 / — |

Measured on `42fd3c3f7e`, 2026-11-30. CLI in FAST with default settings, one request and up to 128 output
tokens.

| Model | Hardware | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| MiniMax M3.1 Flash | USB4 pair | DSpark | 2,048 / 8,192 | 52.0 / 44.4 | — |

### Strix Halo prefill

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings except where marked TURBO. Measured
pairs used host-only USB4 transport with the 2bq layout. CLI rows at 32,500 tokens come from one run.
HTTP runs discarded warm-up.

| Model | Hardware | Route | Profile | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| MiniMax M3.1 Flash | USB4 pair | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 319.0 / 720.1 / 720.7 |
| MiniMax M3.1 Flash | USB4 pair | HTTP | FAST | 1,923 | 307.1 |

### Strix Halo HTTP cohorts

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings. C denotes concurrent clients. Aggregate
wall-clock tok/s include TTFT, with up to 128 output tokens per request after warm-up. Runs used short
prompts and the listed slot settings.

| Model | Hardware | Server | C1 | C2 | C4 | C8 | C16 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| MiniMax M3.1 Flash | USB4 pair | 8 slots | 20.4 | 29.4 | 41.8 | 57.6 | 58.3 |

### Earlier measurements

Sources: [performance records](../../performance.md) and [current optimization evidence](../../optimizations.md#minimax).

All rows: EXL3 trellis weights at 3.06 bpw, two Strix Halo nodes TP2 over USB4, greedy reference.
The engine is Production; the qualified optimization sets below are public and on by default.
The [grouped host prefill scheduling changes](../../minimax-grouped-prefill.md) default on for
grouped calls whose every member has at least 2048 rows. Balanced 7940-token prompts measured
2.3–2.6% lower prefill time with identical complete token IDs; unbalanced small tails use the ordinary path.

| Mode | Prompt / context | Measured result | Build / exactness |
|---|---|---|---|
| Combined prefill | 8K, defaults (exact), warm second session in the process, 3 runs | **12.24-12.25 s = 669 tok/s** (first run 13.30 s); 3.40 M GPU clocks per token per GPU. Measured before #626; fresh-process figures with the current defaults in the next rows | main `ae06f9466`; state hashes equal on both ranks in every run |
| Prefill, exact defaults, fresh process (cold): MoE tail rows on the pipelined kernel (default; `STRIX_MMX_PREFILL_PIPE_TAIL=0` turns it off, same bits) | 8K / 32K, pair, first prefill of a fresh process, valid runs only | **12.47 s = 657 tok/s / 50.91 s = 644 tok/s** vs 12.68 / 51.81 s with the tail rows off (-213 / -901 ms) | #626; logits identical on/off (768 rows at 8K, 256 at 32K), state digests equal on both ranks |
| Prefill, FAST profile `STRIX_MM_FAST_PREFILL=1`, also selected by `--profile fast` when the switch is unset, which is what `strix-minimax-rank` and `strix-minimax-serve` resolve with no `--profile` (`--profile exact` or `--baseline` keeps the exact tier; BF16 flash attention on layers 40-59, `msa-flash-bf16-l40-v1`) | 8K / 32K, same method, 1-2 valid runs | **11.92 s = 687 tok/s / 48.06 s = 682 tok/s** (-6.0 / -7.2 % vs exact) | #626; gate PASS at 8K (KL 0.0012, top-1 99.7 %) and 32K (KL 0.0029, top-1 99.6 %); layers 30-59 pass at 8K only (fail at 32K), explicit only |
| Prefill, row-group flash attention `STRIX_MM_PF_MSA_FLASH=3` on layers 40-59 (explicit opt-in; not part of the FAST profile) | 8K (3 prompts, 768 rows) / 32K (2 prompts, 512 rows), pair, exact reference on the same binary | **Quality gate PASS at 8K and 32K.** Mode 3 alone: KL 0.0057 / 0.0139, top-1 99.0 % / 98.6 %, dNLL -0.0019 / -0.0038. Mode 3 with `STRIX_MM_FAST_PREFILL=1`: KL 0.0063 / 0.0033, top-1 99.1 % / 98.4 %, dNLL +0.0018 / +0.0066. **Speed not established:** nine 8K timing runs against the FAST profile were all rejected by the kit's validity rule (driver queue evictions of 9-770 ms inside the timed window); the rejected warm runs gave 11.08-12.21 s for the FAST profile and 11.23-11.26 s with mode 3, no resolved difference | Mechanism from #725; gate run 2026-11-17 with the unchanged rule (KL <= 0.02, top-1 >= 93 %, dNLL <= 0.01). Mode 3 stays explicit until a valid timing shows a gain |
| Greedy decode | 1K / 8K benchmark prompts, cold | **43.30 / 45.06 ms/token** (23.10 / 22.19 tok/s); 44.57 / 46.10 ms/token on `8cc30ac0` (256 tokens) | public tree of PR #59; ranks agree, reference IDs equal |
| Combined prefill | 8K benchmark prompt | **14.04 s**, 583 tok/s (alternating arms in one process, 13.85–14.29 s); **45–50 %** of the calculated 6.3–7.0 s kernel floor; 17.731 s on `e0bad3d1` (baseline 21.874 s) | #334 `c225cdaa2`; both ranks' state/final rows equal the references |
| Fresh combined prefill | 32K benchmark prompt | **63.48 s**, 516 tok/s (three runs per arm, both orders); **41–46 %** of the calculated 26–29 s kernel floor; 91.508 s on `e0bad3d1` | #334 `c225cdaa2`; result hash equal in all six runs, ranks agree |
| Combined prefill, same process | 1K / 8K, alternating arms | **2.49–2.52 / 13.85–14.29 s**; on `561de319`: 2.73–2.77 / 20.3–20.8 s, 0.848–0.853× / 0.783–0.797× baseline time | #334 build; state/final-row checks equal on both ranks |
| Batch, fresh process per arm | N=1 / N=8, 1K benchmark | **43.92 / 130.24 ms/step** (N8: **61.4 tok/s aggregate**, calculated) | `8cc30ac0`; each row equals running alone; batch invariance passes |
| DSpark | JSON / Python / prose | **59.96 / 36.93 / 27.05 tok/s**; 54.4 / 34.1 / 24.1 tok/s on `8cc30ac0` | PR #70 `fbd43423`; IDs equal greedy |
| Served, C1 / C2 / C4 / C8 | 8 distinct ~190-token prompts, 256 tokens | **22.0 / 32.2 / 44.5 / 55.7 tok/s** aggregate (repeat run 22.1 / 32.5 / 45.1 / 56.1) | main `e6ce78571`; every request's IDs equal the request alone |

Prompt kinds are unspecified for the prefill and batch benchmarks. Fresh-prefill rows are single runs;
the 1K first-use result was **3.509 s**. The combined run later hit its time limit in another arm; only completed
measurements are quoted. New prefill defaults in `561de319` include tiled dense projections, batched attention/router
and exact-fit MoE row tiles. They preserve the production identity.

Exchange-boundary defaults in `8cc30ac0` are qualified at 1K/8K/16K (16K synthetic repetition): matched
replays save **4.20 / 2.82 / 3.09 ms/token**. In fresh-process batch A/B, N1/N8 fall from **48.22 / 134.03**
to **43.92 / 130.24 ms/step**; the earlier N8 slowdown was traced to GPU thermal/power throttling under
sustained load (about 96 °C, shader clock −20 % within ~100 s), not to the engine. The rows above are
cold-start numbers from fresh processes; under sustained serving, measured decode is about 5 % and prefill
about 15 % slower on this cooling (29 sequential requests: 44.9 → 47.2 ms/step). This does not justify a general serving speed claim. Later selective MoE/attention defaults are listed in the [catalog](../../optimizations.md#minimax).

**Quality gate : passed** the pre-registered eight-text evaluation, including two independent,
byte-identical TP2 runs and all prompt/regime checks. Mean KL to the exact reference is **0.1449** versus
**0.1425** for the production CPU arithmetic. Top-1 agreement is **0.47 percentage points lower** than the CPU
reference, within the pre-registered 2-point margin; next-token accuracy differs by **+0.01 point**. This
qualification is conditional on those eight texts; it supersedes the earlier two-prompt failure.

## Every shipped MiniMax default

- `STRIX_PF_P1` bit 0: packed MUL1 decode in the PAIR/PIPE prefill MoE kernels, on by default (`=0` restores the scalar decode); bitwise-equal output; 8K TTFT -1.3 %. Read once on the host, so restart both ranks.

The changelog of every default-on MiniMax lever with its measured gain, exactness evidence and off switch is in
[measured gains](../../measured-gains.md); the full catalog is [docs/optimizations.md](../../optimizations.md#minimax).
Related notes: [grouped host prefill scheduling](../../minimax-grouped-prefill.md), [MSA prefill](../../minimax-msa.md),
[session cache](../../minimax/session-cache.md), [DSpark admission and qualification](../../engine/serving/dspark-auto-qualification.md).
Serving: [serving](../../serving.md).
