# Decode defaults (D-055)

The final measurement campaign compared the decode switches on the same binary and node: dense A8 profile, MTP
windows 2/4/8, 256 tokens, eight workloads (code, English and Spanish prose and chat, French prose, a document
summary, an agent prompt with tool calls). These defaults follow from it. Every one of them only changes which
drafts are proposed and which verify window runs; the target verifies every token, so the output is the output
of the same command with the switches given explicitly (the gates below check it).

## Draft profiles (`include/strix/qwen35/mtp/mtp_draft_profiles.hpp`)

The engine takes every asset explicitly: the MTP sidecar is a local file with SHA-256 and provenance pins. A
*draft profile* names a qualified sidecar and its best decode setting:

| profile | sidecar | min-p default | campaign, decode vs the base draft at 0.85 (geometric mean, 8 workloads) |
|---|---|---:|---:|
| `base` | the published Q8_0 draft | 0.85 (D-022) | — |
| `distill-d` | distilled draft, round 1 (`mtp/distill`) | 0.7 | +8.2 % |
| `distill-g` | distilled draft, round 2 | 0.7 | **+10.0 %** (English/Spanish prose +14-15 %) |

- `--mtp-draft-profile NAME` fills the sidecar's logical name, size, SHA-256, source repository/revision/path and
  converter revision/SHA-256s, so a command needs only `--mtp-sidecar PATH` (the file still has to match every
  pin: the loader checks them). An explicit pin that disagrees with the profile is an error.
- Without `--mtp-spec-min-p`, a run with a row set (`--mtp-target-window-rows-set`) takes the min-p of the
  draft identified by `--mtp-sidecar-sha256` (or by the profile); an unprofiled sidecar keeps 0.5 and a single
  target window still does not stop the chain early. An explicit `--mtp-spec-min-p` always wins.
- **Recommended:** `--mtp-draft-profile distill-g` (`mtp_recommended_draft_profile`), for the command line and
  for `--http-serve` (same flags).

Measured per arm (tok/s, cluster node 2; acceptance rises with the distilled drafts, the lower min-p proposes
more drafts per cycle):

| arm | code | ES | EN | EN chat | ES prose | FR prose | ES summary | agent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base draft, 0.85 | 53.7 | 39.7 | 39.7 | 46.1 | 42.0 | 45.2 | 55.2 | 53.4 |
| distillD, 0.7 | 56.4 | 45.2 | 44.7 | 49.7 | 47.0 | 47.3 | 59.3 | 54.7 |
| distillG, 0.85 | 54.8 | 40.0 | 44.8 | 49.5 | 47.0 | 45.1 | 56.9 | 54.9 |
| **distillG, 0.7** | **57.3** | **45.6** | **45.1** | **50.6** | 47.5 | 47.5 | **63.0** | **55.3** |

## Context n-gram extension: `auto` by default

`--mtp-ngram-draft` (D-047) now has three modes, default `auto`:

- `auto`: on wherever it is admissible (draft chain, prefix windows, greedy, one request, the D-022 controller),
  including every request of `--http-serve`; off under sampling, cohort requests, golden dumps and the survival
  controller. Its own per-request gate is the detection of editing requests: the would-be extension is scored
  against the emitted tokens every cycle (host only), and rows are proposed only while their learned acceptance
  is at least 0.5, i.e. while the output is copying the context.
- `on` (or the bare flag): required; the command is rejected where it cannot run.
- `off`: disabled.

A server request can set `"ngram_draft": true` (on where admissible) or `false`; the response's `strix` object
reports `ngram_rows` and `ngram_accepted`.

Campaign (tok/s, decode): document correction English 81.1 → 85.8 (+5.8 %), Spanish 80.3 → 86.5 (+7.7 %);
English chat 46.1 → 46.2 and Spanish summary 55.2 → 55.0 (the gate did not open: within noise).

## Greedy lookup draft (history copy): opt-in

The history-copy drafter (`include/strix/spec/lookup/history_copy.hpp`, identity `mtp-history-copy-gpu-v1`) keeps the
last 2,048 committed tokens of the request. Before each greedy MTP cycle it looks for the newest earlier occurrence of
the last eight tokens (the pending token included). On a hit it proposes the tokens that followed, as many rows as
every matching occurrence agrees on (at most the 7 draft rows of the window), and the cycle skips the predictor
forward. A miss costs one host scan and the cycle drafts as before.

- Default: off (`STRIX_MTP_HISTORY_COPY` unset or `off`). Opt in with `STRIX_MTP_HISTORY_COPY=gpu` at startup. It
  is admitted in FAST and TURBO on greedy native prefix windows with the ordinary controller. It only proposes; the
  target verifies every row on the same window owners. EXACT, QUALITY loops, baseline, YaRN, golden dumps, sampling
  and the survival controller decline it with a named reason. A server request with `"ngram_draft": false` turns it
  off for that request.
- One binding covers the command line, the served lone lane and every served cohort lane (each lane's greedy runtime).
  `--print-effective-config` and `GET /v1/capabilities` report `mtp_history_copy` (requested, admitted, reason,
  identity). Responses report the probe counts, hits, proposed, verified and accepted rows and `probe_ms`.
- The probe runs on the host: the history ring is host memory and the cycle branches on the result. The proposal is
  the same rule the earlier one-block device pass computed (`strix-mtp-history-copy-tests` checks both forms).
- Device evidence required before it becomes a model's default: identical ids and state digests with `off` and `gpu`
  (command line, served C1 and C4) and a per-class decode-time win (copy and control prompts) on that model:
  `tests/mtp_history_copy_gpu_gate.py`. EXACT admission additionally needs that identity receipt in EXACT.

## Adaptive depth by decode regime

Set `STRIX_SPEC_ADAPTIVE_DEPTH=regime` to evaluate separate model acceptance histories in the shared block arbiter.
The policy learns a history for each context band, content class, and solo or cohort request. It prices the draft and
the physical verification width before selecting depth. The production policy remains the default, and
`STRIX_SPEC_ADAPTIVE_DEPTH=off` explicitly selects it.

Set `STRIX_SPEC_CONTENT=code` or `STRIX_SPEC_CONTENT=prose` for homogeneous workloads. The other accepted classes
are `general`, `math`, and `copy`. Request bindings can pass a content class in `StepParams`.
The native MTP depth controller also reads this content setting when `STRIX_MTP_DOMAIN` is unset.

In `strix-spec-stats`, `depth_proposed` counts proposals sent to verification at each depth. The historical field
`depth_offered` counts comparable positions, and `depth_accepted` counts their accepted prefix. Use
`depth_accepted[d] / depth_offered[d]` to estimate conditional acceptance. The warm verify cost table uses
linear windows. Tree observations supply their own surcharge estimate.

## Resident verify windows: on by default

Fixed-depth greedy MTP cycles on a closed HIP target window feed the verify window from the drafter's device words
(`STRIX_MTP_RESIDENT_WINDOW`, `include/strix/spec/mtp/mtp_window_schedule.hpp`) instead of staging the drafts
through the host first. The target sees the same input tokens and runs the same launches, so the class is EXACT:
token IDs and logits match the host-staged window.

- PLE models are admitted when every PLE step is the window's PLE rows entry. The host n-gram lookup of that step
  reads the window's actual tokens. Those tokens are the drafter's words, collected once per window after the drafter's
  readiness event (`spec::MtpResidentDraftCollection`). The completion hook reuses the same collection.
- Default ON. `STRIX_MTP_RESIDENT_WINDOW=0` restores host-staged windows. `--baseline` / `STRIX_BASELINE=1`
  and YaRN rotary resolve it OFF unless set explicitly. Under YaRN an explicit `1` is refused by the admission.
- Tails, adaptive depth, transactions, distributed stages, window observers and draft logging keep the host-staged
  window.

## Gates

- Options contract (`strix-hip-mtp-decode-options-tests`): min-p by draft identity, profile pins, disagreeing and
  unknown profiles, the three n-gram modes and where `auto` stays off.
- Engine: the default command gives the tokens of the command with the explicit switches (min-p and
  `--mtp-ngram-draft`), replay error 0; the server's tokens equal the command line's with the same mode.
