# Measuring post-mix drafting and prefix replay

Use [post_mix_ab.py](post_mix_ab.py) on a free, single visible gfx1151. It compares one experimental
schedule with its off switch. It leaves all defaults unchanged. Run from a clean checkout with a
strict release build of `strix-hip-decode-token` from that checkout and the matching ROCm installation.
Set `ROCM_PATH` for a nonstandard installation. The compiler must support HIP wave32 for gfx1151.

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
| `feedback` | Observed forecast trials, planning and a live cut. Inspect squared error per reached row, accepted histogram, width choices and fallback counts. |
| `replay` | Omit `--draft`. A separate cache-off run and an exact edited-suffix restore at the expected frontier are required. |

Use `--pairs 0` for just the diagnostic comparisons. The default four pairs alternate order after
the identity gate. Each load gets a discarded first request. Diagnostic runs check all token IDs,
the terminal prompt logits, every committed FP32 vocabulary-row hash, its recomputed chain and
the complete state digests and components. Draft runs require graph capture and reuse. Timed runs
omit digest and graph tracing and must reproduce the same IDs. Use `--base ring` with `--arm batch`
to test batching with ring storage fixed on both sides. Change the profile only in a separate run.

The replay case uses T=2048, a fixed byte budget and one optional checkpoint. It edits token
12,287 of 12,351 (zero-based), invalidating the final mark at 12,288. The unchanged ladder should
restore 8,192 rows. The 64-token guard should restore 10,240. The test stops if the expected
checkpoint was unavailable. Check the cold publication cost as well as the edited turn.

Read `comparison.json` together with each arm's effective configuration, capabilities, requests,
logs and result. The first-text time excludes empty policy events. The post-first rate divides
the remaining tokens by the interval between first and last committed server publications.
It is separate from the engine decode time, prompt time and total client wall time. Compare
paired deltas and medians across prompt classes and lengths, including noise and cold costs.
An identity check or a shorter kernel interval alone cannot qualify a default.
