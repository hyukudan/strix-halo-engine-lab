# Scoped A/B gate runner

`gate.py` is a Python 3 standard-library command launcher and evidence comparator.
It does not load models, resolve execution plans, generate identity text, or select
arithmetic or schedules. Model semantics and tensor/state mappings belong in explicit
engine adapters. Description files must not supply printed identities. Existing
engine gates and independent reference establishment remain necessary.

From the repository root, with Python 3.9 or newer:

```sh
python tools/strix-gate/gate.py tools/strix-gate/example-job.json --output gate-evidence
python -m unittest discover -s tools/strix-gate -p 'test_*.py' -v
```

The example executes synthetic CPU commands for two ranks in each arm. Its emitted
identity, startup, receipt and digest strings are test literals, not engine results.
Keep generated evidence and reports untracked and private: receipts retain the full
inherited environment, commands, working directories and unmodified output bytes.
The output directory must not already exist. Relative paths resolve against the
launcher's current directory, except a command's argv paths use its optional `cwd`.

## Served prefix-cache A/B

Use [serve_turns.py](../serve_turns.py) for a two-turn HTTP chat on each fresh
server. Turn two sends the original user message, the actual assistant reply
(including any streamed reasoning), and the next user message. The client times
the first nonempty content or reasoning delta and records the server's prefill
time and reused token count when available.

Start the cache-off server with your engine's normal options and run the first
capture. Restart the server and any peer ranks with the cache-on switch, keeping
the model, profile and capacity fixed, then run the second capture.

```sh
python3 tools/serve_turns.py capture --url http://127.0.0.1:8080 \
  --prompt-file prompt.txt --follow-up-file follow-up.txt --out off
python3 tools/serve_turns.py capture --url http://127.0.0.1:8080 \
  --prompt-file prompt.txt --follow-up-file follow-up.txt --out on
python3 tools/serve_turns.py compare --off off/serve-turns.json \
  --on on/serve-turns.json --require-hit
```

For interleaved repeats, pass all off receipts to `--off` and all on receipts to
`--on`. The report includes each TTFT and the median per turn and arm. It checks
identical request bodies and complete ordered token IDs on both turns. With
`--require-hit`, every cache-on follow-up must report reuse. A reported hit on
turn one or in the cache-off arm fails the cold control. Logit and state equality
are covered by the engine-specific gates.

The client also works with [serve-decode.sh](../../scripts/bench/common/serve-decode.sh)
via `--client-cmd 'python3 tools/serve_turns.py capture --prompt-file /path/to/first.txt --follow-up-file /path/to/second.txt'`
from the repository root. It takes the URL and output directory from `KIT_URL`
and `KIT_RUN_DIR` and writes `client-result.json` for the runner. Pass the same
unrelated `--warmup-file` in each arm to discard the first request after load.

## Job schema: `strix-gate/v1`

The complete executable example is [example-job.json](example-job.json).
Unknown fields, duplicate JSON keys, nonfinite JSON numbers, unsupported schemas,
invalid types, duplicate selectors, and missing or duplicate rank commands are errors.
The schema has these required fields:

| Field | Contract |
|---|---|
| `schema` | Exactly `strix-gate/v1` |
| `engine`, `ticket` | Nonempty strings, retained as supplied |
| `sources` | Object with nonempty string identifiers `A` and `B`; caller provenance labels, not verified source/build attestations |
| `ranks` | Sorted unique nonnegative integer array; `[0]` for a single rank; **`[0,1]` for a pair** |
| `commands` | Objects `A` and `B`, each an array with exactly one command for every required rank |
| `compare` | Object with arrays `stdout_keys`, `stderr_witnesses`, `digest_fields`; at least one selector overall |

Optional `env` is a string-to-string environment overlay. Optional `timeout_s` is a
finite positive number of seconds (default 60) for the whole arm, including launch.
Every command contains `rank` and a nonempty `argv` string array. Optional `cwd` is a
nonempty path; optional command `env` overrides job `env`, which overrides the
inherited environment. Commands run without shell expansion, with stdin closed.
The caller must declare all required ranks; the engine label does not infer topology.

Every arm launches all its ranks **before waiting for any rank**. Arms run in A/B
order. Output goes directly to separate binary files, avoiding pipe backpressure
between peers. Exits, launch failures and timeouts are recorded per arm/rank.
Timeouts terminate the process group on POSIX and use the system `taskkill /T /F`
with direct-process fallback on Windows. Wrappers must stay in the foreground and
wait for their children; detached processes and remote execution lifecycle management
are outside this runner's contract. A job may use foreground remote launchers, but
rank cleanup on the remote host remains their responsibility.

## Evidence selectors

All selectors apply independently to **every required rank in both arms**.
Comparisons are A-rank-N versus B-rank-N; ranks are not presumed equal to each other.

- `stdout_keys`: strings selecting fields from a whole stdout JSON object,
  JSON object lines, or anchored `key=value` / `key: value` lines. Dots traverse
  nested JSON objects (literal dotted keys in assignment lines). JSON values keep
  their types, list order and repeated record order; object member order is ignored.
  Assignment values keep text after delimiter/outer whitespace trimming. A present
  JSON `null`, empty list or empty string is a value; a missing key is not evidence.
- `stderr_witnesses`: UTF-8 regular expression strings, applied to **raw bytes**
  with multiline mode. Compare ordered full-match bytes, represented as hex in the
  canonical extract. Capturing groups do not remove other matched bytes. No match
  or an empty match fails. Use anchored whole-line patterns such as
  `^auto-prefill identity [^\n]+$` and
  `^rank [01] prefill \[mla\] identity [^\n]+$` to include complete witness text.
  CR bytes are preserved and compared. Selectors deliberately omitting text cannot
  establish equality of that omitted text.
- `digest_fields`: objects `{ "stream": "stdout", "key": "state_fnv", "format": "fnv64" }`.
  Stream is `stdout` or `stderr`, extracted using the same key rules. Formats are
  `fnv64` (exactly 16 hex characters) and `sha256` (64). All occurrences must be
  nonempty valid strings and compare literally, including hex letter case.

Duplicate-key or nonfinite JSON evidence is refused. Other non-JSON log lines are
ignored unless an assignment selector matches them. A malformed JSON line cannot
supply a requested field. Repeated records remain ordered and must have the same
count and values. stdout/stderr capture itself never decodes or normalizes bytes;
key extraction uses UTF-8 with lossless surrogate escaping.

## Receipt and verdicts

`result.json` has `engine`, `ticket`, `sources`, `commands`, `runs`, `verdict`,
`elapsed_s`, `files`, and `differing_fields`, plus a scope statement. Commands retain
resolved `cwd`, argv, arm, rank, label and effective environment. Runs retain arm,
rank, stdout/stderr artifact names, exit code, timeout flag and launch error.

`files` maps relative artifact paths to SHA-256: `job.json`, each raw stdout/stderr
file, and each arm's canonical extract. `result.json` excludes itself from this map.
Canonical JSON uses sorted object keys, ASCII escapes and LF endings. Every mismatch
names the field, rank, arm, reference arm and expected/actual values; evidence and
execution failures also name arm/rank and their expected/actual condition.

Verdict priority is `ERROR` (execution failure), `MISSING-EVIDENCE` (absent/invalid
requested evidence), `MISMATCH` (different present values), then `PASS`. Failure
information is retained even when a higher priority verdict applies. CLI exit status
is 0 for `PASS`, 1 for other completed verdicts and 2 for invalid input or I/O errors.
Invalid jobs are refused before execution and do not emit a completed receipt.

`PASS` means equality **only for the requested evidence**. It does not establish
complete model/token/logit/state fidelity, a reference's correctness, byte equality
of unselected logs, numerical qualification, or a native GPU execution. Request
complete token IDs, all required state/logit digests, and complete identity witnesses
for the engine/configuration being qualified. Do not replace engine-specific gates
or report `EXACT` solely because this runner returned `PASS`.

## CPU tests

The command above runs **25 tests**: equal captures and artifact hashes, value,
witness and digest mismatch, missing key/witness/digest, malformed digest, evidence
missing in both arms, nonzero exit, timeout with partial capture, launch failure,
both ranks, rank-1-only mismatch/missing witness, concurrent pair rendezvous,
ordered tokens, JSON type distinctions, environment precedence, output preservation,
CLI, extraction, stderr digests and invalid input. Synthetic stderr includes the
`decode_identity`, `auto-prefill identity ...`, `decode attention identity ...`,
`rank R prefill [mla] identity ...`, build and startup witness forms. Synthetic
stdout includes Qwen, DeepSeek and MiniMax receipt keys. These checks execute host
fixtures; they do not execute any engine binary.

## FAST logit gate: `fast_logit_gate.py`

A FAST identity (one that changes result bits) is qualified against the exact identity on
teacher-forced logits. `fast_logit_gate.py` (Python 3.9+, numpy) is the shared reducer; the
engine-specific part is only the launcher that runs one arm and the dump hooks of that engine.

```sh
# on each node, right after the arm's engine process exits (one fresh directory per run)
python tools/strix-gate/fast_logit_gate.py seal --dir RUN --rank 0 --arm X --run-id ID \
    --binary BIN --rows 256 --prompt chat=chat.u32 --env MODE=fast --select --attest sel_mode=3 \
    --not-before START_UNIX
# anywhere, with every rank's dumps and manifests in one directory per arm
python tools/strix-gate/fast_logit_gate.py compare REF CAND --ranks 0 1 --tokens chat=chat.u32
python tools/strix-gate/fast_logit_gate.py compare REF REF2 --ranks 0 1 --tokens chat=chat.u32 --expect-identical
```

`seal` refuses a missing, short, stale (older than `--not-before`), nonfinite or already sealed
dump and otherwise writes `manifest-r<rank>.json`: run id, arm, rank, binary sha256, the
launch environment, each prompt's token-file sha256 and each dump's size, sha256 and width.
`--attest sel_mode=N` must equal the mode the engine itself wrote into its selection dump, so an
arm whose switch was not applied cannot be sealed under the wrong name.
For a FAST candidate failure capture, `seal --capture-nonfinite` (and `witness --capture-nonfinite`
if a witness is used) retains the original hashes and complete dumps. `compare` returns FAIL and
includes `pooled.nonfinite_candidate` with `--json`. Nonfinite reference or null logits still give
no verdict. Use the v2 quality gate for promotion; v1 is retained to reproduce historical audits.

`compare` re-hashes every dump against its manifest, requires different run ids for the two
arms and the same prompts, rows and vocabulary slices, then prints per prompt and pooled
KL(ref || cand), top-1 agreement and the NLL change on the real next tokens. The default rule
is pooled KL <= 0.02, top-1 >= 0.93, dNLL <= 0.01 (`--max-kl`, `--min-top1`, `--max-dnll`).
`--expect-identical` is the control for two runs of one identity: any logit or selection
difference fails. Exit 0 = pass, 1 = fail, 2 = identity or input defect (no verdict).

### Floor-relative dNLL (DeepSeek V4.1 FAST prefill only)

```sh
python tools/strix-gate/fast_logit_gate.py compare EXACT CAND --ranks 0 1 --tokens ... \
    --dnll-rule floor --engine ds41 --profile fast-prefill --null-arm NULL_S1 --null-arm NULL_S2 --null-arm NULL_S3
```

Labels are the true next tokens, so a change that carries no information about the text costs
E[dNLL] = KL in expectation: on DS41 every layer-0 change (a one-ulp null included) re-routes MoE
rows and lands at KL ~0.01, dNLL +0.011..+0.014, above the absolute 0.01. For that profile the dNLL
limit is relative to this floor: `--dnll-rule floor` makes it mean + 2 sd (n - 1) of the pooled dNLL
of at least three layer-0 null-control arms (`--null-arm DIR`, sealed runs) measured against the
same reference, on the same prompts and the same binary as the candidate. KL <= 0.02 and
top-1 >= 0.93 are unchanged. Example (DS41 20 prompts x 64 rows): nulls +0.01408 / +0.01140 /
+0.01111 give mean +0.01220, sd 0.00164, limit +0.01547; arms +0.01203 and +0.01458 pass, +0.01600 fails.

Refused with exit 2 (no verdict): fewer than three nulls, a null whose binary differs from the
candidate's, whose prompts or token files differ, or whose run id repeats the reference, the
candidate or another null; `--null-arm` without `--dnll-rule floor`; floor with
`--expect-identical`; and any `--engine` / `--profile` pair that `DNLL_POLICY` in the script does not
grant the floor rule. Today the table holds two entries, `ds41` / `fast-prefill` and `minimax` /
`fast-prefill` (next section); every other engine and profile keeps the absolute dNLL <= 0.01 (the
default, unchanged). Widening the table is a policy
decision. Under the floor rule the report prints and records (`pooled.dnll_rule` in `--json`) the
rule, engine, profile, each null (run id, arm, env, rows, KL, top-1, dNLL), mean, sd, the limit and
the absolute 0.01 verdict as a reference column; with the default rule `pooled.dnll_rule` records
`abs` and the limit.

Floor comparisons also require `seal --execution-witness execution-rR.json` on
the reference, candidate and every null, on every rank. Missing or incompatible
evidence is exit 2, with no verdict. Arm names, `--env` and `--attest sel_mode`
do not establish control eligibility. The launcher/engine must emit this JSON
from the executed configuration and the completed dumps; sealing preserves it
as `execution` and checks its binding to the run:

```json
{
  "schema": "strix-fast-execution/v1",
  "run_id": "unique-run-id", "rank": 0,
  "binary_sha256": "<64 lowercase hex digits>",
  "engine": "ds41", "profile": "exact",
  "model_sha256": "<64 lowercase hex digits>",
  "numerical_config_sha256": "<64 lowercase hex digits>",
  "control": {"kind": "layer0-null", "layer": 0, "magnitude": 1, "unit": "ulp"},
  "prompts": {"<prompt-name>": "<same structured entry as the sealed prompts map>"}
}
```

`prompts` must contain the full token counts/hashes, row counts and dump
names/sizes/hashes/widths (plus selection records/mode when present) described
above, computed by the producer. The placeholders are not usable evidence.
`model_sha256` identifies the complete ordered model asset bundle;
`numerical_config_sha256` hashes the canonical resolved numerical configuration,
including effective switches, arithmetic, tensor layouts and selection policy,
excluding only the separately recorded control perturbation and its random seed.
Producers must use the same canonical encoding across arms and ranks.
The exact reference and nulls must match both identities and use profile `exact`;
the candidate must match the model and witness `ds41` / `fast-prefill`.
Reference and candidate use `"control": null`. Only the one-ULP layer-0 identity
above is admitted as a control. Rank identities must agree; each rank binds its
own binary and dumps. Reports include the first rank's execution evidence.

Trust boundary: these are trusted launcher/engine statements, not signatures or
proof derived from logits. The gate cannot detect a producer that misreports
execution or a deliberately rewritten manifest. CLI engine/profile labels are
checked against the sealed witness. This change defines the consumer contract;
it does not add a native witness producer. Runs without producer evidence cannot
use the floor rule; do not create evidence by relabelling existing runs.

Producer: `strix-deepseek41-prefill-quality MODEL manifest.tsv OUT RANK BUDGET GATE_DIR` (gate mode). Per prompt
of n tokens each arm prefills P = (n - 64) / 128 * 128 rows from position 0 with the arm's policy (the
exact suffix replay, or `fast3b<R>`'s bounded decoder replay), then teacher-forces the 64 rows [P, P + 64)
from that state. Rank 0 writes 65 rows per prompt (the prefill's last row, then the 64) as
`GATE_DIR/<arm>/q-<prompt>-tf-r0.f32`, the prompt's first P + 64 tokens as `GATE_DIR/tok/<prompt>.u32` and
`GATE_DIR/<arm>/execution-r0.json` from the executed configuration (profile `exact` for `exact` and the
`n_l0_s<seed>` layer-0 nulls, `fast-prefill` for `fast3` / `fast3b<R>`). When the prompts run in several
processes (one per GPU ticket), `merge_parts.py RUNDIR RUN ARM...` joins the per-process witnesses of an arm
(refusing any disagreement on binary, model, numerical configuration, profile or control, a prompt in two
parts, or a dump that no longer matches its entry) into one with `run_id` `RUN-ARM`; then `seal --rows 65
--execution-witness` and `compare --ranks 0`.
Mean plus two sample standard deviations from three controls is an empirical
policy threshold, not a confidence bound or model-fidelity result. Synthetic
host tests establish validation and arithmetic only; compiler, native execution,
model fidelity and complete-workload qualification remain separate gates.

DS41 gate arms explicitly disable inherited decoder replay unless their label sets a bound.
Witnesses record the resolved replay mode and hash the actual target and effective overlay
contents; both ranks must agree on that content. The producer uses `row_split=false` and
128-aligned prefill boundaries. Its evidence does not qualify row-split serving or arbitrary
tails. Whole-run replay rejects snapshots, group passes and decoder deferral; serving needs
an explicit admission contract for scheduler/cache operations before qualification.
### Onset-matched floor (MiniMax FAST prefill)

```sh
python tools/strix-gate/fast_logit_gate.py compare EXACT CAND --ranks 0 1 --tokens ... \
    --dnll-rule floor --engine minimax --profile fast-prefill --null-arm N1 --null-arm N2 --null-arm N3
```

On MiniMax one fp16-surviving ulp anywhere flips near-tie block selections (top-16) and expert
routes (top-4 of 128), so a layer-0 null already lands at KL ~0.5, top-1 ~88 % and a dNLL that
swings by +-0.1 between seeds: a floor built on it would pass anything. The rule therefore matches
the null to the candidate: each null is a one-ulp change of the attention output (the tensor MSA
flash replaces) at the candidate's FIRST FAST layer, and the gate checks the null's control layer
against the candidate's witnessed layer set. With >= 3 such nulls (distinct seeds, same binary,
prompts and reference) the candidate must pass all of (`MM_FLOOR` in the script):

| check | rule |
|---|---|
| `kl`, `top1` | pooled KL <= max(0.02, mean + 2 sd of the nulls); top-1 >= min(0.93, mean - 2 sd): the floor only relaxes the absolute bar |
| `dnll` | pooled dNLL <= min(max(0.01, mean + 2 sd), 0.03): never tighter than the absolute 0.01, never looser than 3 x 0.01 |
| `kl_q50`, `kl_q90` | each per-row KL quantile <= max(mean + 2 sd of the nulls' same quantile, tolerance 1e-3 / 0.02): a diffuse shift cannot hide under heavy null tails, and a one-ulp null's median row (rounding only, KL ~1e-5) does not demand bitwise arithmetic; `kl_q99` is reported only (the tail is chaos, and one null site flips fewer near-ties than a FAST layer set) |
| `sign` | rows with abs(dNLL) >= 1e-3: one-sided binomial P(X >= worse) >= 0.01 against p0 = max(0.5, pooled null worse share); more chaos adds rows, not slack |
| `copy` | copy rows (the last 8 prompt tokens occurred earlier and were followed by the true token; token-only, the same rows for every arm): next-token misses beyond the reference's <= worst null + max(1, ceil(1 %)) |

The absolute KL / top-1 / dNLL verdict is printed and stored (`pooled.abs_pass`) as a reference.
The candidate must differ from the reference only in its FAST layer set: every receipt lever other
than `minimax.msa_flash` / `minimax.linear_order` must be equal, and so must every recorded switch outside
the explicit FAST allowlist (`STRIX_MM_PF_MSA_FLASH`, `STRIX_MM_PF_MSA_FLASH_LAYERS`, `STRIX_MM_FAST_PREFILL`,
`STRIX_MMX_PF_ORDER`). The chunk-invariant linear order (`minimax.linear_order` =
`invariant:mmx-pf-linear-s1-v1`) changes MoE / dense rounding in every layer, so its FAST layer set is all 60 layers:
onset 0, layer-0 one-ulp nulls, and an exact reference that differs only by `STRIX_MMX_PF_ORDER`.
Receipts omit defaulted switches and cannot distinguish them from unconsulted switches; a
one-sided entry outside that allowlist is therefore refused, even if it explicitly selects a default.
Mean + 2 sd of three controls is a policy threshold, not a bound: a candidate drawn exactly like
the nulls fails one such check about 11 % of the time (t with 2 degrees of freedom).

### Witness producer: `witness`

```sh
python3 fast_logit_gate.py witness --dir RUN --rank R --run-id ID --binary BIN --rows 256 --select \
    --attest sel_mode=4 --prompt NAME=TOKENS.u32 --engine minimax --engine-log RUN/rR.log --model MODEL_DIR \
    --out RUN/execution-rR.json
python3 fast_logit_gate.py seal ... --execution-witness RUN/execution-rR.json
```

Run by the launcher on the rank's node after the engine exits. The MiniMax adapter reads the
rank's process route receipt (`strix-route-receipt {...}`): engine; profile `exact` (MSA flash
off, EXL3, default prefill identity), `fast-prefill` (MSA flash on, otherwise the same) or
`other`; `fast` = MSA flash mode (10 + `STRIX_MM_PF_MSA_FLASH`: 11 one-term, 12 two-term) and
layers; `numerical_config_sha256` over the effective levers and switch set without output-only
switches, and `config` = those levers and switches (for the comparison above).
The index-projection WMMA member additionally requires `minimax-index-proj-executed` records,
emitted after the prefill completion fence: matching rank, executed layer mask and each sealed
prompt's token count and little-endian token FNV-1a64. A selected startup lever alone is insufficient.
The control
comes only from the engine's own null-control lines in a lab diagnostic build:
`DIAG attn ulp: layer L seed S rows N pos0 P values V prompt "NAME"`.
The prompt name is a JSON string matching a sealed prompt. All events must use one layer and seed,
have positive row/value counts and a row span inside that prompt; every sealed prompt must have
an event. Unlabelled, malformed and incomplete control logs are refused. The lab emitter must
supply these prompt identities; this gate does not add native diagnostic instrumentation.
`model_sha256` binds every file's relative path, size and full-content SHA-256, including all tensor
payloads and large-file middles. Producing a witness reads the complete model bundle; keep assets
immutable from execution through witness generation. Regenerate older header/sample-based witnesses.
The prompts map is the one `seal` computes. Same trust boundary as above: launcher statements,
not proofs of which assets, binary or log belong to a completed run.

When both arms carry selection dumps (`PREFIX-<prompt>-sel-r<rank>.u32`; MiniMax writes them
with `STRIX_MM_QUALITY_SELECT=1` next to `STRIX_MM_QUALITY_OUT`), `compare` also reports, per
layer, the (row, head) slots whose selected block set differs and the first layer and position
where the arms part. This is a cross-run comparison: after the first difference the arms see
different activations, so later differences include propagation, not only local rounding.

`python -m unittest discover -s tools/strix-gate -p 'test_*.py'` covers it with synthetic dumps.

### TURBO relative bar: `compare --mode turbo`

`--mode fast` (default) is the absolute FAST bar above, unchanged. `--mode turbo` judges T (the candidate) against a
reference pack R measured on the same E (the exact arm): `compare E T --mode turbo --reference-pack-arm R_DIR ...`.
Per row, U95(KL_T-KL_R), U95(disagreement_T-disagreement_R) and U95(dNLL_T-dNLL_R) must each be <= 0 (one-sided 95 %,
paired rows). Optional absolute safety limits: `--turbo-max-kl`, `--turbo-min-top1`, `--turbo-max-dnll`. `--null-arm`
controls are measured against E and reported (not a verdict input).

The normal-approximation intervals treat sampled rows (and paired T-minus-R differences) as independent
observations with finite variance and enough samples for the approximation. Tokens within a prompt may be
correlated, making these intervals overconfident; they do not establish prompt-level uncertainty or model
qualification. Such claims require independently sampled prompts and prompt-level resampling or another
validated treatment of clustering. Task Wilson intervals likewise assume independent Bernoulli trials.

Pack identity: `seal --model-sha SHA` records the weights/pack sha (else the execution witness `model_sha256` is used).
E and T must share it unless `--candidate-sha` declares T's; R may differ from E only with `--reference-sha` equal to R's
sealed value. Every participating rank, including null controls, needs a valid SHA-256 digest. A declared digest
must agree with an available execution witness. Missing, invalid, undeclared or mismatching identities are errors (exit 2).

`--task-results JSON`: `{"tasks":[{"name":"t1","category":"code|math|retrieval|tools|json|prose","E":{"passed":8,"total":10},"T":{...},"R":{...}}]}`.
Per category and overall the receipt carries passed/total/rate and a Wilson 95 % interval per arm. Checks per category:
T's drop vs E must not exceed R's drop unless the T and R Wilson intervals overlap; absolute drop of T vs E <= 5 points
code/math, 2 retrieval, 1 tools (override `--task-drop-limit CAT=POINTS`); json must pass 100 % for T.

Verdicts and exit codes: PASS 0, FAIL 1 (every failing check is named), error 2, NO-REFERENCE 3 (no `--reference-pack-arm`
or a task without `R`; never PASS, but a failing check still reports FAIL).

`--receipt OUT.json` writes `strix-turbo-receipt/v1`: `verdict`, `failing`, `commit` (`--commit`), `binary_sha256` {E,T,R},
`pack` {calibration (`--calibration`), E_sha, T_sha, R_sha}, `run`, `hardware` (`--run-manifest JSON`, free keys such as
hardware, gpu_clock_mhz), `routes` {effective_config: lines of `--effective-config FILE`, execution_witness from the seals},
`metrics` (mean + 95 % interval for T and R), `checks`, `tasks`, `controls`, `performance` (`--perf JSON`: tok_s,
bytes_per_token, ttft_ms, p95_ms; absent keys are null and listed in `missing`).

## FAST gate v2: `gate_v2.py`

A FAST lever changes result bits. The gate asks whether its arithmetic moves the model's predictions more than the
limits allow. On long prompts and on MoE models, two things unrelated to the lever can make that ruler fail:

- **Routing chaos.** A MoE router picks a few experts per token from hundreds. A rounding-sized change upstream flips
  some picks, and the flips cascade through the layers. Even a change that is only a different summation order
  (exact class) moves the logits this way, so the plain gate charges the lever for the reference's own chaos.
- **Biased labels and too few rows.** dNLL taken on the reference's own greedy tokens is pushed up by any change.
  With 64-256 rows its standard error is as large as the 0.01 limit.

v2 keeps the limits: KL <= 0.02, top-1 >= 0.93 and dNLL <= 0.01. It changes where they apply and what they are
measured on.

**FAST verdict: per class and total (the class rule).** The FAST verdict is given by each content class (final at
>= 800 scored rows; 13 windows of 63 rows = 819) and by the total over all windows, in the replay and the free-running
run alike. Each bar is max(absolute, mean + 2 sd of the K >= 3 null arms) on the same rows (KL; top-1 disagreement;
dNLL, capped at 0.03), the per-arm null values pooled row-weighted over the class or the total. With fewer than three
null arms the bars stay as before this rule: a class at max(absolute, 1.5 x its null), the total at the absolute limits.
A receipt that passed under the per-window rule still passes, unless one of its windows has top-1 below 0.85 (the old
window bar allowed that only when its null disagreed on more than 10 % of rows). With three or more null KL arms but no
per-arm null top-1 / NLL, the top-1 and dNLL bars are the absolute ones. A window only fails
the catastrophe guard: KL > max(0.06, 3 x its mean null KL) or top-1 < 0.85. The per-window bars of the table below are
still printed as `[advisory ...]`, but they do not decide. The pooled free-running KL and the free route-flip ratio
<= 1.5 still apply. Why: with 63 autocorrelated rows per window, a one-seed null with a 30-50 % coefficient of
variation and 52 windows x 3 bars x 2 runs that must all pass, a lossless candidate fails some window with high
probability, while a regression confined to one domain still fails its class. The same rule applies wherever
`gate_v2.window_stats` / `verdict` run with the FAST tier (`qual`, `fast_logit_gate.py --rule v2`). TURBO keeps the
per-window rule of the table, with its catastrophic window limits (KL 0.5, top-1 0.70).

Under the class rule the dNLL standard error is the se of the scored rows (window, class or total), no longer capped at
1.5 x the null's se: an exact replay null has se ~1e-4, which made the dNLL test two-state at the window's own noise.
TURBO keeps the cap.

| rule | what is measured |
|---|---|
| R1 route replay (MoE engines) | The lever arm replays the reference's expert ids and weights at every router call, so KL, top-1 and dNLL measure arithmetic, not route flips. Separately, the route flip rate of the lever running free (its own routes) is divided by the flip rate of the null arm running free. That ratio must be <= 1.5. |
| R2 null-relative window KL | For each window, the KL limit is max(0.02, 1.5 x the null arm's KL on that same window). The null is a one-ulp perturbation, measured under the same replay as the lever. The pooled limits follow the null floor below. Top-1 and dNLL limits stay absolute per window. |
| R3 held-out dNLL | dNLL is scored on token ids that neither arm generated: the recorded continuation of the text. The gate refuses a window of at least 32 rows, or a pooled set of at least 32 scored rows, if all of its labels equal an arm's own top-1. At least 800 scored rows are needed pooled, and the standard error is printed. |

| R2b three states per window | Top-1 and dNLL pass at the limit (disagreement <= L = max(0.07, 1.5 x the null's disagreement); dNLL <= 0.01), fail above the limit plus 2 standard errors of the window's rows (TURBO: dNLL se at most 1.5 x the null's se on that window) and are UNRESOLVED in between. An unresolved window is cleared only by its content class (`--classes C.json`, declared before scoring; default the prompt-length band with a manifest, else one class): the class rows are pooled and judged by the same rule, final on >= 800 rows. |
| R4 reference check | A window is "reference suspect" when the lever beats the exact reference by more than 3 se and the paired lever-minus-null difference is also below -3 se. A window is "off-distribution" when its reference NLL exceeds max(3 x median, median + 2 nats). Either condition holds the verdict. The ordinary gate uses the median of the judged set when it has at least three windows. [Frozen R4 qualification](#frozen-r4-qualification) uses the original windows of each preregistered content class and judges replacements against the same fixed bar. A sparse class is provisional and the pooled bar is diagnostic. |

### Frozen R4 qualification

Keep the plan, record, approvals and receipts private. Intake independently pins the plan before capture, then the final
record and intake approval before candidate scoring. The trusted executor attests the runs, and intake supplies the
receipt pins from that evidence. The gate verifies the supplied pins, chronology, identities and bytes. Intake establishes
who ran and approved the work, that execution IDs are unique, and that text remains held out. Use pins obtained from that
authority. Hashing files supplied by the scorer does not establish provenance.

The `strix-gate-r4-plan/v2` JSON has the following fields.

| Field | Value |
|---|---|
| `schema`, `set_id`, `registered_at_ns` | Schema, unique set identifier, and UTC registration time in Unix nanoseconds |
| `reference` | `model`, `checkpoint_sha256`, `tokenizer_sha256`, `tier` (`exact` or `base`), `profile`, `build_sha256`, `device_class`, `regime` |
| `format`, `vocab`, `partition` | `head`, `steps` or `spool`, exact output vocabulary width, and the primary R2 grouping (`content` or `band`). The verdict covers both groupings. R4 uses content classes. |
| `routes` | `mode`, sorted router `layers`, and `top_k`. Use `none` with empty layers and zero top-k for dense models and `replay` for MoE qualification. `trace` is diagnostic-only. |
| `originals`, `reserves` | Original name to slot, and original name to ordered same-class/band reserves of the form `{"case": "...", "slot": {...}}` |
| `extensions` | Original name to longer head selection with `rows`, `labels_sha256` and the fixed `reason`. Select it before scoring. |

A slot has `class`, `band`, `tokens`, `ids_sha256` (the full prompt/forced history), `rows` (scored rows), and
`labels_sha256`. Hash ordered token IDs as signed little-endian 64-bit integers. Head scores the last `rows` IDs
with one extra, unscored logit row. Spool scores IDs at indices `[1, rows + 1)` and must embed the complete IDs.
Steps scores the last `rows` IDs and requires the slot's `first_position` and consecutive steps from zero. The
executor attests the full inputs used for head and steps. Replay slots declare `route_calls`, the ordered list of
`[layer, rows]` pairs for every router call in the window, including repeat visits to a layer.

Freeze reads REF and REF2, verifies bitwise-equal logits and routes from separately attested runs, and publishes a
`strix-gate-r4-frozen/v3` record. A reserve must be the first listed for its slot and the original must exceed its
frozen class bar. An extension must preserve the original prompt, labels and byte-identical tail including the final
unscored row. The ledger pins the tail and qualification rechecks it. The reference-only selection requires independent
approval. Each new version records the full ledger and is published exclusively. At most 10% of originals, rounded down,
and one case per class/band cell may change, counting both reserves and extensions.

All document pins use SHA-256 of JSON with sorted keys, ASCII escapes and compact separators (`,` and `:`).
For the record use its printed payload digest. Supply the reference identity in a separate JSON file.

- Reference bundle `strix-gate-r4-ref-runs/v1` has `schema`, `plan_sha256`, `previous_sha256` (null at freeze,
  parent record digest at substitution) and `arms` keyed by the names supplied to the CLI.
- Pre-score approval `strix-gate-r4-intake/v1` has `schema`, `qualification_id`, `plan_sha256`, `record_sha256`,
  `approval`, `approved_at_ns`, `reuse_approval` (null for a qualification identified by the plan's `set_id`,
  otherwise a separate held-out reuse approval), `candidate` (`lever`, `profile`, `build_sha256`), `tier`,
  `allow_null_floor`, `null_order` (ordered CLI null arm names), and `null_controls` (arm name to the applied control
  identity). Use the receipt's evaluation-order tag, or `route-nudge/<layer>/<seed>` for an applied route nudge.
- Scored bundle `strix-gate-r4-runs/v1` has `schema`, `intake_sha256`, `record_sha256`, `null_order` and `arms`.
  Each arm entry in either bundle has `role`, `identity`, `run_id`, `started_at_ns`, `finished_at_ns`, and `windows`.
  Roles are `reference`, `reference-repeat`, `candidate`, `null`, and for replay also `candidate-free` and `null-free`
  (the first scored null's control). Identity is the plan's reference for REF and repeat, the intake candidate for
  candidate roles, and `{"reference": <plan.reference>, "control": <approved order identity>}` for null roles.
- Each window in a receipt has `slot`, `vocab`, `logits_sha256`, `routes_sha256`, `stderr_sha256`, and `replay_sha256`.
  Supply null for unused hashes. Replay binds `routes/<case>.<arm>.rte` for REF, REF2 and the two free arms, the replay
  input SHA for scored CAND and NULL, and `log/<case>.<arm>.stderr` for every arm. Each route file must match the
  preregistered call sequence, row counts and top-k, with distinct expert IDs within each row. Each replay receipt
  must show complete consumption of the pinned REF routes. Dense mode requires no route files.

```sh
G=tools/strix-gate/gate_v2.py
python "$G" r4-plan-digest plan.json
python "$G" r4-freeze original.r4.json --r4-plan plan.json --r4-plan-sha256 "$PLAN_PIN" \
  --out REF_OUT --manifest original.tsv --reference-identity REF-identity.json --ref REF --ref-repeat REF2 \
  --r4-runs original-runs.json --r4-runs-sha256 "$REF_RUNS_PIN"
python "$G" r4-substitute original.r4.json next.r4.json --r4-sha256 "$PREVIOUS_PIN" \
  --replaced ORIGINAL --by RESERVE --reason "$REASON" --approval "$APPROVAL_ID" \
  --out RESERVE_OUT --manifest reserve.tsv --reference-identity REF-identity.json --ref REF --ref-repeat REF2 \
  --r4-runs change-runs.json --r4-runs-sha256 "$CHANGE_RUNS_PIN"
python "$G" qual OUT --format head --manifest effective.tsv --ref REF --cand CAND --null NULL \
  --cand-free CANDF --null-free NULLF --reference-identity REF-identity.json \
  --r4-frozen approved.r4.json --r4-sha256 "$RECORD_PIN" --r4-intake intake.json --r4-intake-sha256 "$INTAKE_PIN" \
  --r4-runs scored-runs.json --r4-runs-sha256 "$SCORED_RUNS_PIN" --json gate.json
```

Omit the free-arm flags for dense models. The manifest and every live arm must match the effective inventory, even
with `--cases`. Each content class and prompt band needs at least 800 scored rows. A content class also needs three
originals for R4 calibration. JSON reports the other grouping in `pooled.secondary_classes`.
A retrospective freeze uses `--retrospective`. Use `--r4-diagnostic` for retrospective or legacy records and for
trace mode, with `--trace-diag LOG` for trace counts. Diagnostic runs exit 2. Engine diagnostic counts do not attest
matched rows, top-k or the identity of the reference comparator.

### Null floor for the pooled bars

On some engines the exact null itself fails a pooled bar: on GLM-5.3 (4 windows x 255 rows) the one-ulp null scores
pooled KL 0.141 and dNLL +0.052 against the exact reference, and top-1 0.9304 (se 0.008), so no arm, the exact null
included, could pass KL <= 0.02. **By default, these calculations are advisory only:** the gate still judges
PASS/FAIL with the original absolute pooled bars. `qual --allow-null-floor` explicitly opts into using the relaxed
null-relative bars to decide PASS/FAIL; the JSON records `pooled.null_floor.enabled`. Without the opt-in, a candidate
failing any absolute pooled bar remains FAIL, regardless of the advisory null-floor result.
When explicitly enabled, a pooled bar is judged against the pooled null of the same windows:

| bar | engaged when the pooled null ... | limit when engaged (relax-only) |
|---|---|---|
| KL | + 2 se > 0.02 | max(0.02, null + 0.02) |
| top-1 | - 2 se < 0.93 | min(0.93, null - 0.01) |
| dNLL | + 2 se > 0.01 | max(0.01, null + 0.01) |

The pooled null is the row-weighted mean of the null arms over the same windows; se is the row standard error of the
first null (top-1: binomial). A bar without the null's evidence (no null top-1 or null NLL rows; KL without per-row
null KL has se 0) stays absolute. The margins are the FAST allowance on top of the floor: one paired standard error of
lever-minus-null at ~1,000 rows on GLM (KL 0.019-0.023, top-1 0.007-0.010). The floor never relaxes a window, a class
or the route flip ratio, and it is never applied silently: the `NULL-FLOOR` line prints every pooled bar with its null,
se, limit and result, and names the bars that pass only under the floor (JSON `pooled.null_floor`).

Exit 0 = PASS, 1 = FAIL, 3 = UNRESOLVED (provisional: the lever stays opt-in for the unresolved classes), 4 = HOLD
(reference check: examine the exact path on those windows, then re-run), 2 = no verdict. No verdict is given in these cases:
- fewer than 800 pooled rows;
- no null arm;
- labels that are greedy ids;
- a replay that did not consume the whole reference record;
- a null that moved no weight, or a null equal to the reference (KL 0: a bitwise re-run or an absorbed perturbation);
- route files that describe different router call sequences.

The receipt prints, per window:
- rows;
- KL with its limit and that window's null KL;
- top-1;
- the content class and the reference's own NLL;
- dNLL with its standard error (and the null's dNLL and se), the pass and fail thresholds and the window state;
- flip rates and their ratio;
- the replay record counts.

Then it prints the pooled line.

**Engine side (shared route tap).** A MoE backend binds `include/strix/moe/route_file.hpp` in one place, right after
its router writes the selected ids and weights. Three environment switches drive it:
- `STRIX_MOE_ROUTES_OUT=FILE` records each free-running call as consumed by the experts, including any null nudge.
  A replay arm with recording enabled captures its local routes before replay.
- `STRIX_MOE_ROUTES_IN=FILE` replays the calls. The layer, row count and top-k of every call must match the record,
  otherwise the run stops with an error. One exception is row-sequence replay: when a call has the record's layer and
  top-k but another row count, the arm splits the same token rows into other calls, and from there on each layer
  replays its own row stream in order (`rechunked_calls` in the receipt). Only the reference's final layer may then be
  a trimmed prompt tail. Its receipt counts `tail_unreferenced_rows` (arm rows left on their own routes) and
  `tail_dropped_rows` (reference rows not replayed). `qual` reports the three counters per arm and refuses any tail
  row above `--replay-tail-rows N` (default 0). The frozen-plan path replays call for call and refuses all three.
- `STRIX_MOE_ROUTE_NULL=LAYER:SEED` is the one-ulp null. Every selected weight of that layer moves by one FP32 ulp, up
  or down by a seeded hash.
- `STRIX_MOE_ROUTE_STATS=1` is a statistics mode that never changes ids or weights. It counts, per layer and per call
  width, the calls, rows, assignments and distinct experts per call, and the rows a one-expert-per-tile grouped GEMM
  pads at tile heights 16 and 64. The exit line gains a `"stats"` object. It reads only the ids. An engine that
  publishes call views (`RouteViewScope`; the Inkling 2 Mini HIP and CUDA forward does) counts only the live rows of a
  call, so empty or not admitted cohort slots and width padding never count. It also adds `"padding_rows"`,
  `"union_bytes"` and a `"visits"` table: per layer visit, expert image, phase and route form, the format, the weight
  bytes per expert, `u_sum` and `union_bytes = u x expert bytes`. The tap waits on every router call, so while it is on,
  the server declines its captured programs and runs eagerly. A stats-only tap keeps the eager cohort lanes, which
  route the cohort rows in one call. The server returns the receipt so far as `"moe_route"` in `GET /api/status`, under
  the same access rule as `"route"`.

At exit the process prints one `strix-route-file/v1 {json}` line on stderr. It holds the records written and consumed,
the local flips per layer (the arm's own picks against the replayed ones) and the null's nudge count. With no switch
set, the tap does nothing. Replay needs eager execution; a captured graph is refused.

**Several prompts in one process.** When a path contains `{seq}` (for example `routes/w{seq}.exact.rte`), an engine
that runs a prompt list calls `route_tap_sequence(i)` before prompt `i`. Each prompt then gets its own file, its own
counters and its own receipt line, exactly as if it ran in its own process. One model load then serves every window of
an arm. The gate files each receipt line under its window by the path it names. Without `{seq}` nothing changes.

For a route-tapped engine, `qual` scores the replayed and free-running logits separately on the same held-out
history. For each, it applies the tier's pooled, window and class checks against the corresponding null control.
Both must pass, and the free-running expert ID flip ratio must pass. Maximum and RMS weight deltas are reported
for matching experts. Use the free-running verdict to decide the effect of weight drift on model outputs.
Capture logits for both free arms. A non-finite free-running candidate logit or route weight fails qualification.

```sh
# option_qual runner output (arms: REF {"routes":{"out":true}}, NULL {"routes":{"in":"REF"},
#   "env":{"STRIX_MOE_ROUTE_NULL":"0:1"}}, FAST {"routes":{"in":"REF"}}, FASTF / NULLF {"routes":{"out":true}})
python tools/strix-gate/gate_v2.py qual OUT --ref REF --cand FAST --null NULL --cand-free FASTF --null-free NULLF
# sealed strix-fast-dump arms for a dense run
python tools/strix-gate/fast_logit_gate.py compare REF CAND --ranks 0 --tokens p=p.u32 --rule v2 --null-arm NULL
```

Qwen HIP kit: `scripts/bench/qwen/fast-gate-v2.sh` (one model load per GPU ticket, resumable; arms in
`fast-gate-v2-arms.json`: REF, NULL, FAST, the free-running FASTF / NULLF, and the single levers Q / G / R).

**Prefill head dumps and engines without a route tap.** A prefill quality tool that writes the logits of a prompt's
last rows (`<case>-<arm>.f32`, rows x vocabulary FP32, no header) is read with `--format head`. The manifest
(`NAME TOKENS IDS_PATH` per row) gives the prompt IDs. Row `j` of a dump is scored against the prompt ID that follows it,
so the labels are held-out text; the last row is checked for finiteness and has no label, which leaves 63 scored rows per window of
64. An engine that has not bound the route tap runs every arm free. KL, top-1 and dNLL then include the route flips,
which is a harder test than replay. The R1 flip ratio comes from the engine's per-layer trace lines
(`{"diag":1,"case":...,"arm":...,"layers":[{"router_ids":N,...}]}`, `--trace-diag LOG`). `router_ids` counts the
reference's experts missing from the arm's selection. The slots are prompt rows x traced layers, the same for the
candidate and the null, so the ratio is unit-free. A window with no trace line for either arm adds no flips. A trace
line for only one of the two arms is no verdict.

```sh
python tools/strix-gate/gate_v2.py qual DUMPS --format head --manifest windows.tsv \
    --ref exact --cand m16_sh_eng_fast3 --null n_l0_s1 --trace-diag rank0.log --json gate.json
```

A missing or malformed arm file is a defect of the evidence (exit 2, no verdict), never a FAIL.

A lever that passes the FAST v2 limits and has a measured speed gain is qualified per prompt-length regime (the profile table's
`fast_regimes` rows) and runs under `--profile fast`.

`qual --null-control-witness WITNESS.json` checks an explicit launcher record against the bytes consumed by the gate.
The document is `{"schema":"strix-gate-null-witness/v1","cases":{CASE:{ARM:RECORD}}}` and covers the reference
and every null arm for every scored case. Each record carries `binary_sha256`, `model_sha256`,
`numerical_config_sha256`, `logits_sha256`, and `control`. The binary, model and configuration excluding the control
must match the exact reference. Its control is JSON null. A null control has the engine's versioned `order` and positive
integer `applications`, or is the MoE route-file one-ulp control exactly as its `strix-route-file/v1` receipt reports
it (`layer`, `seed`, positive `nudged`). For head captures also bind `head_ids_sha256` to the SHA-256 of the full prompt's little-endian
uint32 IDs. Step and spool captures include their labels in the hashed logit file. The launcher must collect these facts
from the executed arms. The checker validates the binding of that record to the inputs. Disabling the check permits
historical fixtures with no launcher record.

Tier promotion uses `qual --promotion --frozen-qualification PLAN.json SHA256
--held-out-witness WITNESS.json --json RECEIPT.json`, with the normal capture options.
The frozen plan includes a null envelope. The witness has schema
`strix-gate-held-out-witness/v1`, `plan_sha256` and a `cases` map from case to arm to
capture record. Each arm records `ids_sha256`, `logits_sha256`, `binary_sha256`,
`model_sha256` and `numerical_config_sha256`. For reference and null arms, add the
order control and, for head dumps, the head IDs digest specified above. A replayed
case also includes both free-running arms with the same execution identities as
their corresponding replayed arms. The promotion receipt records the verified
plan, witness, binary and pack digests. Sealed-arm comparisons remain available
for historical evidence and bit-identity checks.

`promote.py` is that launcher, one band spec (`strix-promotion-band/v1`, data only) per ladder band:
`promote.py band SPEC --stage reference` captures the reference and null arms and freezes the plan (window IDs,
classes, per-window reference NLL, null envelope); it refuses once a candidate capture exists, so publish the
printed plan SHA-256 first. `promote.py band SPEC --stage candidate --receipt RUN.log` captures the candidate arms,
writes the witness, runs `qual --promotion`, takes the manifest draft from the `promotion_reference` the engine's
profile receipt reports for the lever (the promotion key: full device product and `pack=|route=|ranks=` scope),
times ABBA at both band ends and the recorded run (or reads `--samples` from an external harness), and seals the
entry with `check_promotion_manifest.seal()` (`--manifest` appends it). The pack identity is
`strix::pack_content_identity()` (`promote.py pack PATH` prints the same digest).

For preregistered qualification, `qual --frozen-qualification PLAN.json SHA256` pins the complete case set, content
classes, IDs and class-specific R4 reference distribution. Publish the SHA-256 before collecting the candidate.
The plan has `schema` equal to `strix-gate-frozen-qualification/v1`, a `windows` map from case to
`{"class": CLASS, "ids_sha256": DIGEST}`, and a `reference_nll` map from class to at least three previous reference-only
window NLLs. Hash little-endian uint32 IDs in order: the full prompt for head captures, the scored labels for step and
spool captures. The gate validates those IDs against the consumed evidence and reports the pinned digest and bars.
A window above its frozen class bar holds the verdict even with only one window in the new run. The ordinary
reference checks still apply.
The plan may also declare a `null_envelope` of `max_kl`, `min_top1` and `max_abs_dnll`. It requires
`--null-control-witness` and applies to every null in every window before the gate averages the controls, even
when `--allow-null-floor` is enabled. A control outside the approved envelope invalidates the evidence. The plan
sets these bounds before candidate scoring for its own regime.
`--document-uncertainty` additionally reports the cluster standard error for pooled dNLL. Supply a `document`
identifier for every planned window and reuse it for windows from the same source document. The report assumes
independent documents, weights by scored rows, and shows an unavailable cluster SE when there is only one document.
The diagnostic leaves the verdict's row-based rule in effect.

`qual --r4-assess ORIGINAL_NLLS.json`, with `--classes` and `--manifest`, adds an **R4 DIAGNOSTIC ONLY** report on
stderr after the ordinary verdict. Supply one original reference mean NLL per window, grouped by content class (for
example, `{"prose": [1.1, 1.3, 1.5]}`). The report fixes each class's median and R4 bar from those original values,
marks classes with fewer than three originals as provisional, and checks scored rows by content class and prompt band.
Its “would be” assessment has no qualification authority. The ordinary gate finalizes stdout, JSON and exit status
before diagnostic I/O. The diagnostic reads a regular file and emits at most 4 KiB to stderr on a best-effort basis.
If stderr aliases a gate input or output, the diagnostic is refused and a one-line notice goes to a separate terminal
when available.
The full-stderr-pipe tests fill an OS pipe through `fill_pipe` in `test_gate_v2.py`: `os.set_blocking` where the
Python provides it for pipes, otherwise the Windows pipe handle mode (`PIPE_NOWAIT`), restored to blocking before the
gate runs. They run on POSIX and on Windows Python 3.10+; `FullPipeFixture` covers a writer blocked on the full pipe,
its exit after a bounded drain and its error once the reader is closed.
The independent frozen R4 ledger uses the [pinned plan and run receipts](#frozen-r4-qualification).

### TURBO tier: `qual --tier turbo`

`--tier fast` (default) selects the FAST gate above. `--tier turbo` runs the same reduction with pooled
KL <= 0.12, top-1 >= 0.85, dNLL <= 0.06 and route flip ratio <= 3.0. The per-window rules use
KL <= max(0.12, 1.5 x null), a disagreement floor of 0.15 and dNLL passes at <= 0.06. A window with
KL > 0.5 or top-1 < 0.70 fails outright in either arm. TURBO uses the same evaluation-order nulls,
route replay, held-out labels, reference check (HOLD), declared classes, 800-row minimum for pooled and
final class verdicts, and advisory null floor. The `TIER turbo` line and JSON record the limits.

Under `--profile turbo`, the resolver enables qualified TURBO levers automatically in regimes where a
receipt shows they beat FAST. FAST is the default profile and uses its own quality gate. EXACT is bit-exact.
Use `qual --tier turbo` for option-qualification captures and `compare --rule v2 --tier turbo` for a historical comparison of sealed
dumps. With a declared reference pack, `compare --mode turbo` above gives the relative comparison.

### Held-out window set: `heldout_windows.py` + `heldout/v1/spec.json`

One text set for every engine's gate v2 run, so that R3 (labels are held-out text, not greedy ids) holds by
construction and the windows do not repeat prompts that engine tests already use. `heldout/v1/spec.json` is data: the
documents (Wikipedia 2023-11-01 English and Spanish dump shards, read from row 20,000 in row order, every article in at
most one document; system Python 3.14 and Perl 5.40 library sources; three package FAQ files), each with a content class
(`prose-en`, `prose-es`, `code`, `chat`) and the context bands it serves. Chat documents are multi-turn conversations
(FAQ questions and answers, Wikipedia articles asked about in English and Spanish) rendered with each model's chat
template (`templates`, data). No text is model output; the texts are not stored here, `sources.tsv` (written by
`docs`) lists every input with its SHA-256.

```text
python heldout_windows.py docs --spec heldout/v1/spec.json --root DATA --out DOCS     # needs pyarrow (wiki shards)
python heldout_windows.py render --spec heldout/v1/spec.json --docs DOCS --model deepseek41
strix-tokenize MODEL encode DOCS/<doc>[.<model>].txt > IDS/<doc>.<model>.ids             # per model
python heldout_windows.py cut --spec heldout/v1/spec.json --ids IDS --model deepseek41 --band b32 --tokens 32768 \
    --arms exact,CAND,NULL --out WIN                                                       # WIN/windows.tsv + classes.json
python heldout_windows.py prefilter --dumps DUMPS --manifest WIN/windows.tsv --ref exact --head-rows 64 --out KEPT
```

A window is the first N tokens of its document, so the scored rows (the window's last rows) are ordinary running
text. `prefilter` is the reference-only pre-filter: it reads only the reference arm and drops every window whose labels
equal the reference top-1 on more than 0.95 of its scored rows (near-deterministic text cannot tell a lever from the
reference), and prints how many it dropped; score the kept manifest. Spare documents (`*-spare` bands) replace dropped
windows. Bands in v1: `b32` (15 documents), `b8` (15), `b2` (5).

## GLM scored prefill compare: `glm_score_nll.py`

The GLM rank captures the last N prompt rows' logits with `STRIX_GLM_PF_SCORE_LAST=N` and
`STRIX_GLM_PF_SCORE_OUT=DIR/NAME-tf` (one vocabulary slice per rank). `glm_score_nll.py --dir DIR --ref X1 --test I1
--prompt P.u32 --vocab-size V [--rows 256] [--json OUT]` (V is the model's full vocabulary size) prints NLL ref/test, dNLL (offset-1 target = the scored rule), mean KL and
top-1 agreement. The prompt must be the length being gated: a `.u32` file holds 4 bytes per token (a 32,768-byte file
is an 8K prompt). Tests: `python -m unittest test_glm_score_nll` in this directory.

## Optional quality levers

Run the same host-side evaluator for selective contrastive lookahead and looped depth on
any engine. The capture harness runs and grades the arms. Freeze the qualification plan
and record its SHA-256 before running the held-out captures.

    python tools/strix-gate/q_gate.py --plan plan.json --plan-sha256 PLAN_SHA256 \
        --classes classes.json --tasks tasks.jsonl --manifest tokens.tsv --tokens tokens.jsonl

The plan is a JSON object with these fields.

| Field | Contents |
| --- | --- |
| schema | strix-q-gate-plan/v2 |
| moe | Boolean. Use --routes DIR for MoE. |
| seed | Unsigned 32-bit seed for the random control and bootstrap. |
| setup_sha256 | Digest of the shared evaluation setup, including model, tokenizer, template, decoding policy and seed policy, scorer and warm timing protocol. |
| config_sha256 | Object mapping Ref, Cand, Null-Rand and Null-Pass0 to digests of the resolved arm configurations. |
| dev_sha256 | Nonempty array of development input digests, using the same encoding as the corresponding held-out inputs. |
| items | Object mapping held-out task IDs to objects with prompt_sha256. Math items also carry a predeclared Boolean hard. |
| windows | Object mapping held-out token window names to the five frozen fields below. Window names use ASCII letters, digits, underscores or hyphens. |
| classes_sha256 | SHA-256 of the bytes of classes.json. |

All digests use lowercase hex SHA-256. Use one unique held-out input per item or
window. A token-ID digest hashes the consecutive little-endian unsigned 32-bit IDs.
For each window copy `context_length`, `context_ids_sha256`, `labels_length`,
`labels_sha256` and `window_input_sha256` from the dry runner into the plan.
The two lengths count IDs. The two ID digests use the encoding above.
`window_input_sha256` hashes the ASCII string
`strix-qgate-window/v2\n<context_length>:<context_ids_sha256>\n<labels_length>:<labels_sha256>`
with decimal lengths, LF separators and no final newline. The capture repeats
these fields and uses the composite digest as `input_sha256`. The manifest still
contains scored labels only. Preserve v1 label-only captures as historical evidence.
They cannot qualify under v2. Freeze the development digests before capture.

The classes file uses the gate_v2 mapping from case ID to class. Assign every task
one of factual, math, code_edit or long_reason before seeing its outcomes.

Both JSONL inputs contain one object per case. The fields case, input_sha256 and
setup_sha256 identify the frozen input and setup. The arms object has exactly the four
named arms, each with its config_sha256. Use the same prompts, template and deterministic
decoding or paired seeds in each task block. Ref disables the lever. Null-Pass0 runs
the structural pass with no extra depth, contrast or lookahead. Null-Rand uses the
candidate lever with the confidence selection replaced by the randomized control.

### Task scoring and timing

A task row has warm set to true and order listing the observed measurement order of
the four arms. Run the arms interleaved under the same warm conditions and rotate
the order as the protocol permits. Each arm reports Boolean correct, generated
tokens through the final answer (including reasoning), and wall_ms_to_answer from
request start through the completed answer. An arm may include think_end_token, the
generated token position of its reasoning close, when the template exposes that
event. The receipt reports each arm's median and p90 time and paired Cand/Ref time
ratios per class. Timing is a measured endpoint without a pass threshold.

Each class needs at least 800 complete task pairs and all planned items. The
receipt reports wins, losses, ties, the accuracy delta, a seeded paired 95%
bootstrap interval and the exact two-sided sign test for Cand against each other
arm. A class can veto the overall result.

| Class | Accuracy decision |
| --- | --- |
| factual | Delta at least -1 percentage point and bootstrap lower bound at least zero. |
| math | Delta at least -1 percentage point and a positive net gain on predeclared hard items. The hard-item bootstrap lower bound must be positive to settle the gain. |
| code_edit | Delta at least -0.5 percentage points. |
| long_reason | Cand must beat Ref and both null arms, with positive net wins and Bonferroni-adjusted p below 0.05 for all three comparisons. |

Within each class, the ratio of total generated tokens must be at most 1.00 and the
ratios of medians and p90s at most 1.02. At most 1% of all paired items may be a
correct Ref answer turned incorrect by Cand with under 60% of Ref's output tokens
or with the reasoning close before 60% of the Ref close position.

### Aligned held-out token capture

Use the gate_v2 manifest format for token windows. The manifest contains the
scored next-token labels from independent text. Capture all arms on the same
teacher-forced prefixes. Each arm reports four arrays:

- triggered contains the sorted, unique, zero-based scored positions where the
  optional lever ran. It is empty for Ref and Null-Pass0.
- logits_sha256 contains one digest per scored position of the complete emitted
  logit vector in its original precision, serialized in canonical little-endian
  order. Use the same precision and vocabulary order in all four captures.
- top1 contains the corresponding top-1 IDs.
- nll contains the corresponding per-position negative log-likelihoods of the
  manifest labels, calculated in the same way for all arms.

Capture Cand first for the token trace. For a window with N scored positions and
K Cand triggers, use q_gate.random_positions(case, N, K, seed) to construct
Null-Rand's selection before capturing that arm. This selects K positions
without replacement by ordering the SHA-256 bytes of the UTF-8 string
seed:case:position, with ascending position as the tie break. Exact activation
fractions are checked on these fixed-length paired windows. Free-running task
outputs can have different lengths.

Every Null-Pass0 row and every Cand or Null-Rand bypass must match Ref's raw logit digest, top-1 ID and NLL for
the same prefix. If either Ref or Null-Pass0 records generated task `ids`, both
must record the same complete sequence. The receipt includes triggered-token dNLL and the existing
held-out label and R4 reference checks. For MoE, capture free-running expert routes
on the same Cand-triggered prefixes in the v1 route format, with matched calls for
Ref, Cand and Null-Rand. Write CASE.ARM.routes in the routes directory. Each
window's Cand/Null-Rand route flip ratio must be at most 1.5.

The JSON receipt is written to stdout. Exit codes are 0 PASS, 1 FAIL, 2 invalid
evidence (including parity defects), 3 UNRESOLVED and 4 HOLD for reference or
distribution issues. A PASS requires passing token checks and all four classes.

## Paired quality against a stored BF16 capture

Run the offline scorer from the repository root. It takes a JSON manifest and uses the
qualification kit's full-vocabulary logit records. Store one capture per window, with
the reference and both arms forced through the same token history. Use the same document
identifier for every window of one conversation or source document. Paths are relative
to the manifest. The reference digest is the SHA-256 of the original capture. Declare the
reference dtype from the producer's execution receipt.

```json
{
  "schema": "strix-paired-quality/v1",
  "reference_dtype": "bf16",
  "cases": [
    {"name": "window-1", "document": "conversation-1", "ref": "ref-1.steps",
     "ref_sha256": "<64 hex digits>", "a": "a-1.steps", "b": "b-1.steps"},
    {"name": "window-2", "document": "conversation-2", "ref": "ref-2.steps",
     "ref_sha256": "<64 hex digits>", "a": "a-2.steps", "b": "b-2.steps"}
  ]
}
```

```sh
python3 tools/strix-gate/paired_quality.py manifest.json --resamples 2000 --seed 0
```

A case may set `"format": "spool"` for a spool capture. Supply scored rows only.
The scorer checks the paired record positions, labels and vocabulary sizes and reports
the digests of the bytes it consumed. For step captures, retain the forced prompt and
tokenizer receipts alongside the manifest so the first scored row has the same prefix
on all arms. Freeze the window and document list before comparing candidates.

Perplexity is `exp(mean NLL)`. The ratio uses the same scored labels in the arm and
the reference. The point estimates weight every scored row equally. Each bootstrap
draw resamples whole documents with replacement and computes each arm and A minus B
on that same draw. The JSON gives bootstrap standard errors and 95% percentile intervals.
Use `gate_v2.py qual` for FAST or TURBO qualification.

### Plain-text long windows at 16K, 32K and 64K

`long_windows.py` takes a `strix-long-heldout/v1` source manifest. Each
entry in `documents` declares an `id`, content `class`, `lang` and an ordered
`sources` list of `{"path": "...", "sha256": "..."}` records. Paths are relative
to the corpus root. The builder checks the raw source hashes, normalizes line
endings and joins the UTF-8 text. The compiled documents can travel with their
manifest and `documents.json` without a copy of the source tree.

```sh
python3 tools/strix-gate/long_windows.py docs --spec sources.json --root corpus-root --out docs-out
mkdir -p ids
for doc in docs-out/*.txt; do
    name=${doc##*/}
    strix-tokenize MODEL plain "$doc" > "ids/${name%.txt}.ids" || exit 1
done
python3 tools/strix-gate/long_windows.py cut --spec sources.json --ids ids --head-rows 256 --out windows
```

Use the engine's plain tokenizer with BOS, EOS and chat templating disabled.
The `cut` command writes one gate v2 manifest per length. Each class needs at
least three independently sourced documents for the frozen reference NLL
distribution. Four documents with a 256-row head give 1,020 scored labels per
class at each length. A 64-row head gives 1,008 by using four windows per
document with disjoint scored spans. The contexts of those sibling windows
overlap. `documents.json` maps windows to documents for the gate's optional
document-level uncertainty diagnostic. `provenance.json` records the offsets
and the full-prompt and label SHA-256 digests over little-endian uint32 IDs.
A short document, reused source or repeated scored token sequence stops the
build. Prepare each engine's IDs independently and gate each length separately.

Existing head adapters can consume `b16/windows.tsv`, `b32/windows.tsv` or
`b64/windows.tsv` with the matching `classes.json` and head row count. The same
manifest also works with `qual --format spool-tail --head-rows N` for a
`TMLLOG02` teacher logit spool containing only positions
`length - N` through `length - 2`, inclusive. The reducer verifies all input IDs
and the selected positions before using each position's next input token as
the label. Both formats use the existing null, reference, class and MoE replay
checks. In a promotion spec, set `capture.format`, `capture.head_rows`,
`capture.manifest`, `capture.classes` and `capture.documents` from that band.

`scripts/bench/qwen/fast-gate-v2-long.py prepare` binds the Qwen HIP tiled
teacher capture to these band specs. Its capture validates the engine receipt
for the tiled route, numerical identity, input rows and selected logit count.
Freeze the reference and null captures with `promote.py band SPEC --stage
reference` and publish the plan digest. For a quality-only run, use
`promote.py capture SPEC --arms FAST,FASTF`, `promote.py witness SPEC`, then
`promote.py gate SPEC`. Measure the product path separately on a timing prompt
excluded from the gate documents.
