# Measuring draft scheduling, prefill, prefix replay and chat tool delivery

Use [post_mix_ab.py](post_mix_ab.py) on a free, single visible gfx1151. It compares one experimental
schedule with its off switch. It leaves all defaults unchanged. Run from a clean checkout with a
strict release build of `strix-hip-decode-token` from that checkout and the matching ROCm installation.
Set `ROCM_PATH` for a nonstandard installation. The compiler must support HIP wave32 for gfx1151.

For the Q4K/A8 route use one binary for the entire sweep. The configure step can also use an
existing build with matching options.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DSTRIX_HIP_ARCHS=gfx1151 -DSTRIX_WARNINGS_AS_ERRORS=ON
cmake --build build --target strix-hip-decode-token
```

The following build check requires neither a GPU nor a model. Choose a fresh private output directory
outside the checkout for each command. `OUT` is the parent of those directories.

```sh
python3 -B tools/bench/post_mix_ab.py --binary build/strix-hip-decode-token \
  --check-build --out "$OUT/build"
```

Inspect `build.json` and both CSV inventories. The five added kernel forms must be present in the
engine and the no-model fixture, wave32 with no private segment, dynamic stack or register spills.
The repository-wide scratch guard still applies separately. Inspect compiler occupancy and generated
instructions for the build being measured. Check the planned copies and ring graph reader for a
high-word multiply and remainder correction in the row mapping. The stream mean still divides
the FP32 sum by the stream count. Compare the original kernel code with a same-compiler build
from before the change.

For a device run, set `POWER` to the observed power policy and limit. The harness reads the running
kernel and IOMMU PerfOpt setting. It never writes system settings. Use `--fixture-only --power "$POWER"`
in place of `--check-build` for the device fixture alone. Every live comparison runs it before the
model. It checks all 48 combinations of three tap points, two source types, tight or padded rows,
flat or wrapped storage and individual or batched copies. It checks graph padding and replay,
nonfinite rejection and recovery, then records interleaved event times with the first pass discarded.

For the HTTP comparison use a [Qwen4 target and matching MTP assets](../../docs/models/qwen4-35b-a3b.md),
the supported post-mix draft directory, and a private file of at least 12,351 whitespace-separated
IDs from a continuous text. Use a timing prompt kept separate from quality windows. The engine
must admit the same arithmetic, tile and capacity. Reserve a free loopback port with `--port` if needed.

```sh
python3 -B tools/bench/post_mix_ab.py --binary build/strix-hip-decode-token \
  --model "$MODEL" --draft "$DRAFT" --prompt "$IDS" --power "$POWER" \
  --profile exact --arm ring --out "$OUT/ring"
```

| Arm | Additional evidence required |
|---|---|
| `ring` | Fewer allocated tap bytes and a prompt crossing a wrap. |
| `batch` | Fewer copy launches. Inspect `pitched` for padded input. |
| `tail` | Fewer tapped rows in the server. A short prompt after the long one checks that the floor resets. |
| `feedback` | Observed forecast adjustments, planning and a live cut. Inspect `diagnostic_survival` by draft depth, the accepted histogram, width choices and fallback counts. |
| `mtp-feedback` | Omit `--draft`. Both sides must bind the native burst policy with measured verify costs. Require matched observations, adjusted forecasts and a cut on the candidate. |
| `tools` | Omit `--draft`. Use `--tool-request FILE` to compare direct chat tool events against the same final answer. |
| `replay` | Omit `--draft`. A separate cache-off run and an exact edited-suffix restore at the expected frontier are required. |
| `tile` | Omit `--draft`. Compare the native automatic owner against the stated smaller ceiling. Both sides must serve the same full request and agree on every identity check. |

Use `--pairs 0` for just the diagnostic comparisons. The default four pairs alternate order after
the identity gate. Each load gets a discarded first request. Diagnostic runs check all token IDs,
the terminal prompt logits, every committed FP32 vocabulary-row hash, its recomputed chain and
the complete state digests and components. Draft runs require graph capture and reuse. Timed runs
omit digest and graph tracing and must reproduce the same IDs. Use `--base ring` with `--arm batch`
to test batching with ring storage fixed on both sides. Change the profile only in a separate run.
Use `--tile-max 8192` on a draft arm to require T8192 in both runs. The harness verifies the actual
server tile and context against inspection and the live capabilities against the inspected policies.

For long native Qwen4 requests, first pass the short identity runs. Increase `--context` and `--rows`
separately. For example, start with `--context 262144 --rows 261632 --pairs 0`, then
`--context 1048576 --rows 261632 --pairs 0` to change capacity alone. Only after both configurations
fit, use `--context 1048576 --rows 1048064 --pairs 0` with a sufficiently long private ID file.
The harness requests an unqualified context, checks native RoPE, zero table bytes and matching
model limits, and requires the longer context to remain unqualified. The flat control can exceed
available memory. A refused control is a capacity observation and supplies no timing ratio.
Use `--base ring` for follow-up tests of the other draft arms at a fixed bounded allocation.

For T16384 versus T8192 use a private input of at least 32,768 IDs. The runtime still has to admit
the larger owner. The control uses normal selection. The candidate sets only
[`STRIX_PROMPT_TILE_MAX`](../../docs/engine/prefill/known-prefix-prefill.md#bound-the-automatic-tile).
The harness refuses a fallback to the same tile or below the requested one.

```sh
python3 -B tools/bench/post_mix_ab.py --binary build/strix-hip-decode-token \
  --model "$MODEL" --prompt "$IDS" --power "$POWER" --profile exact \
  --arm tile --rows 32768 --context 33280 --tile-max 8192 --out "$OUT/tile"
```

For chained MTP, use a target with its declared burst policy and pinned sidecar. Choose FAST
or TURBO. Keep `STRIX_MTP_BURST_DEPTH=1` on both sides and vary only the feedback switch.
The harness sets both controls and checks the live cold turn. Compare `diagnostic_burst`
on both sides. A width cut can also come from the original forecast.

```sh
python3 tools/bench/post_mix_ab.py --binary "$BIN" --model "$MODEL" --prompt "$IDS" \
  --power "$POWER" --profile fast --arm mtp-feedback --out "$OUT/mtp-feedback"
```

Each feedback diagnostic compares both forecasts on the same reached rows of the enabled arm.
`observed` is conditional acceptance. `prior` and `forecast` are mean predicted probabilities.
The Brier scores average the squared prediction errors on those rows. Never count the untested
suffix of a shortened window as rejections. Compare the complete A/B timing separately.

The `tools` case takes a private JSON object with just `messages` and `tools`. Provide a
benign task that reliably generates named function calls. The request is greedy, with
thinking disabled. Supply at least 128 real token IDs for the discarded warmup. The chat
request uses its own rendered prompt. This case allows a complete `tool_calls` finish
within the output budget. Both sides must produce identical IDs, content, reasoning,
names and serialized arguments. Random call IDs are checked for consistency within a
response. The client never invokes a tool.

```sh
python3 tools/bench/post_mix_ab.py --binary "$BIN" --model "$MODEL" --prompt "$IDS" \
  --power "$POWER" --profile exact --arm tools --tool-request "$CHAT" --out "$OUT/tools"
```

Inspect `first_name_ms` and `first_arguments_ms` alongside `wall_ms`. A name arriving
before its arguments is a delivery observation. The accepted candidate must close every
call and report an early name on the live stream. Measure the first complete argument
object separately. A single call at the end of the reply can leave that time unchanged.

The replay case caps automatic admission at T2048 on both arms and the uncached reference.
It uses a fixed byte budget and one optional checkpoint. It edits token
12,287 of 12,351 (zero-based), invalidating the final mark at 12,288. The unchanged ladder should
restore 8,192 rows. The 64-token guard should restore 10,240. The test stops if the expected
checkpoint was unavailable. Check the cold publication cost as well as the edited turn.

Read `comparison.json` together with each arm's effective configuration, capabilities, requests,
logs and result. The first-text time excludes empty policy events. The post-first rate divides
the remaining tokens by the interval between first and last committed server publications.
It is separate from the engine decode time, prompt time and total client wall time. Compare
paired deltas and median absolute deviations across prompt classes and lengths, including noise and
cold costs. Prompt rates use the entire engine prompt interval. Logical rate counts all input IDs.
Computed rate excludes the restored prefix. Keep prompt, answer and post-first rates separate.
An identity check or a shorter kernel interval alone cannot qualify a default.
