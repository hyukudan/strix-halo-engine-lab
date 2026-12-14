# GLM prefill BF16 wire

`STRIX_GLM_PF_WIRE_BF16` is ON by default under `--profile fast` and `--profile turbo` on the two-rank HIP pair
(gfx1151), and FAST is the model preset, so a launch with no tier word runs it. `--profile exact` never selects it and
refuses an explicit `1` through the shared profile resolver: EXACT keeps the FP32 messages bit for bit.
`STRIX_GLM_PF_WIRE_BF16=0` on both ranks or `--baseline` (flag or environment form) restore the FP32 messages in any
tier.

## What changes

The TP2 sequence-parallel prefill sends two message classes per sublayer: the all-gather (AG) of the normalized rows
and the reduce-scatter (RS) of the projection partials. With the switch on, both travel as BF16 images, rounded to
nearest even by the shared xport codec (`ExchangeFormat::bf16`, identity `rne-v1`):

- **AG.** The owner packs its normalized rows into the coherent BF16 image; the transport writes the peer rows beside
  them. Owner and peer rows are both widened from their images, so the two ranks project the same full-row image.
- **RS.** The peer rows of the partial are packed straight into the channel's TX slot (`hip::send_packed`, the pack
  kernel's last block publishes; no staging copy). Each row is summed only by its owner. The owner rounds its own
  term in place (`hip::enqueue_round<bf16>`, only the owner half of the tile) and widens the peer's image, so every
  row sum is `rne(rank 0) + rne(rank 1)` whichever rank owns it and whatever the tile layout. Peer rows of the local
  partial are never read again and are not touched.
- **Final hidden gathers stay FP32.** The gathers that feed the LM head, the MTP prompt cache (layer-45 teacher forcing)
  and the drafter seed pass `pair::NormImage::fp32` explicitly, as do the score-dump and grouped-prompt gathers. The
  residual materialization of the last row also keeps its FP32 contract. Decode therefore sees the same hidden
  precision as before; only the trunk's per-layer exchanges are rounded.

An independent wire plan refuses a mismatched FP32 peer. The pack and round kernels count finite overflows in one
shared counter. Each layer range clears it on entry and reads it after its existing exit synchronization (no extra
side-queue synchronization), then clears it again, so a counted overflow fails that prefill only; a serving engine
continues with the next request.

## Cost

The coherent AG image costs 2 bytes per full-row element and the widened RS peer image 4; admission includes both in
the sequence-parallel workspace. The rings keep FP32 capacity because the final hidden gathers are FP32. Each AG/RS
payload is half its FP32 bytes; for 2,048 rows of width 4,096 that is 16 MiB rather than 32 MiB. This is a byte-count
calculation, not measured bandwidth or throughput.

## Identity and selection

The policy has the versioned identity `glm-pf-wire-bf16-v1`. It is an additive profile row (`pf_wire_bf16`): at its
builtin value it is left out of the pair fingerprint and of ladder keys, so EXACT fingerprints and every recorded
`pf_wmma` key keep their bytes. With the wire on, the FAST and TURBO pair fingerprints carry it, and the rank's
prefill identity line composes it with the arithmetic identity (for example
`glm-pf-wmma-x FAST + glm-pf-wire-bf16-v1 FAST`).

The wire format is fixed when the exchange is built, so the tier default is decided once per process by
a startup-scope ladder row (backend `hip`, device `gfx1151`, two ranks), never per request. The rank names the
architecture it bound; inspection without a device resolves for the measured device. The resolver then checks the
route: the unsharded TP2 sequence-parallel `gemv` prefill. The resolver, the `pf-seqpar` receipt and the engine share
one eligibility rule (`rank_defaults::prefill_seqpar_decline`: TP2, the internal communicator, no KV-shard policy,
chunked `gemv` prefill, at least two rows, `STRIX_GLM_PF_SEQPAR` not `0`), because the wire exists only inside the
sequence-parallel exchange. Outside that route the tier default declines to FP32 with the route's reason recorded, an
explicit `1` is refused before load, and the engine refuses the switch when it cannot install the exchange:

| Launch | Wire |
|---|---|
| `--profile fast` / `turbo` (or no tier word), two ranks, sequence-parallel gemv prefill | BF16, `effective prefill-wire=glm-pf-wire-bf16-v1 (...; qualification fast-gate-v2-pass) (profile)` |
| `--profile exact` / `quality` | FP32; an explicit `1` is refused |
| `--baseline` (flag or environment form) | FP32 |
| `STRIX_GLM_PF_WIRE_BF16=0` | FP32 |
| one rank, reference prefill, `STRIX_GLM_PF_SEQPAR=0`, `STRIX_GLM_KV_SHARD=1` | FP32 (tier default declines; an explicit `1` is refused) |
| `STRIX_GLM_KV_SHARD=auto` | FP32 (tier default declines, reason `kv-shard policy`; an explicit `1` is refused) |
| `--max-rows 1` | FP32 (tier default declines, reason `max_rows < 2`; an explicit `1` is refused) |
| `--xch xfer` (external exchange) | FP32 (tier default declines, reason `external exchange`; an explicit `1` is refused) |
| two ranks on a device other than gfx1151 | FP32 (no startup receipt: the tier cell stays unmeasured; an explicit `1` runs it with `qualification unmeasured-device`) |

The receipt's qualification is derived from the pair table, not written by hand: `fast-gate-v2-pass` on the measured
gfx1151 pair (the gate below), `unmeasured-device` for an explicit `1` on another device, `none` with FP32 messages.
The exchange's startup line (`glm prefill wire=bf16 ... qualification=...`) prints the same value.

Both ranks must resolve the same value: the wire plan refuses an FP32 peer, and the pair identity vote carries the
`prefill-wire` line. The switch is read at startup; restart both ranks to change it. The per-prompt selection of the
WMMA prefill bundle is unchanged by it. The bundle's timing receipts (the FAST bands and the recorded TURBO execution)
were captured with FP32 messages; the resolver keeps their execution keys as recorded, without a wire entry, and
decides the wire beside them from its own startup rows. A bundle timing with the wire on in both arms is not part of
those receipts.

## Qualification

FAST gate v2 (`tools/strix-gate/gate_v2.py qual`), two gfx1151 ranks, class FAST against the EXACT path of the same
engine, absolute bars (the null-floor policy was not needed): 10 held-out windows (w0..w9), 2,295 scored rows, 256
head rows, MoE route replay and free-running.

| Scope | Rows | KL | top-1 | dNLL | Verdict |
|---|---:|---:|---:|---:|---|
| pooled | 2,295 | 0.00421 | 0.9795 | -0.00166 (se 0.00215) | PASS |
| class prompt <= 4K | 1,275 | | | | PASS |
| class prompt <= 16K | 1,020 | 0.00379 | 0.9814 | +0.00093 | PASS |

Route replay and the free-running arm both pass. Both content classes are final (at least 800 scored rows each).

Timing, FAST, two Radeon 8060S (gfx1151) over USB4, one 32.5K-token prompt, wire on against the same route with it off
(prompt MTP trim on in both arms): EXL3 prefill 1.44 s shorter, 935.9 tok/s (x1.04); stored `fast_i4` pack 952.5
tok/s. MTP acceptance with the wire on: 97 % at depth 1 and 88 % at depth 2.

TURBO nests the FAST cell, so the FAST receipt is the one receipt of both tiers; the FAST bars lie inside the TURBO
bars.

Set the switch to `0` and restart both ranks to restore the incumbent FP32 messages and codec-free consumer.

The former `kda_state16` declaration was removed because it never had an execution consumer; no state precision was
changed. Its off value is registered as a retired execution-key entry, so the recorded GLM TURBO key keeps its
literal spelling.

Home: the BF16 codec, `send_packed`, `enqueue_widen` and `enqueue_round` live in the shared xport join family
(`src/xport/exchange_join_hip.hpp`); GLM binds its sequence-parallel exchange and mHC consumer to them. No kernel
family is copied here.
