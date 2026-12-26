# Live 2x Strix Halo Coordinator & Cohort Step-Budget Harness

Reproducible verification and benchmarking drivers for:

1. **PR-2a / PR-2b Dual-Role (`--cluster-group` + `--cluster-leader-url`) + Ring Prefill** (`bench_pr2_dual_role.py`)
2. **1x / 2x DP2 Cohort Step-Budget Breakdown (`C=1, 2, 4, 8, 16, 32`)** (`bench_cohort_budget.py`)

Both drivers use Python standard library only (plus `tools/serve_bench.py`) and never modify engine state or weights.

---

## 1. PR-2a / PR-2b Dual-Role + Ring Verification (`bench_pr2_dual_role.py`)

### Print reproducible launch commands & policy template

```bash
python3 scripts/pair/bench_pr2_dual_role.py \
  --print-launch \
  --cluster-group hy4-tp2 \
  --launch-profile turbo \
  --launch-model-gguf /models/Hy4-Flash-Q4_K_M.gguf \
  --launch-rank0-host 10.0.0.1 \
  --launch-rank1-host 10.0.0.2

python3 scripts/pair/bench_pr2_dual_role.py \
  --emit-policy policy.json \
  --launch-profile turbo
```

### Live verification run

```bash
python3 scripts/pair/bench_pr2_dual_role.py \
  --router http://127.0.0.1:8090 \
  --rank0 http://10.0.0.1:8080 \
  --rank1 http://10.0.0.2:8080 \
  --cluster-group hy4-tp2 \
  --rank0-log rank0.log \
  --rank1-log rank1.log \
  --max-tokens 128 \
  --exact \
  --out pr2_live_report.json
```

Add `--solo http://10.0.0.1:8081` (or `--solo-baseline solo_baseline.json`) to populate the `2x vs 1x` scaling table, and `--ring-prompt-tokens 4096` (or `--ring-prompt-file long.txt`) to run the Ring prefill probe.

### Verified phases & invariants

| Phase | Expected behavior |
|---|---|
| `C=1 TP2 (AR85+DFly2)` | `X-Strix-Cluster-Mode: lockstep_pair`, `ownership=joint` |
| `C=1->2 Live Split` | PR-2a stagger: incumbent `lockstep_pair` + late arrival triggers `joint -> local` (`splits +1`, `state_tx_bytes == 0`, placed `{0, 1}`) |
| `C=2 DP2 (1+1)` | Simultaneous `2x TURBO+DFly2`, balanced `{0: 1, 1: 1}`, `replicated_dp` |
| `C=4 DP2 (2+2)` | Balanced `{0: 2, 1: 2}`, `replicated_dp` (simultaneous on PR-2b `slots >= 2` or 2-in-flight + 2-queued on `slots == 1`) |
| `C=0->1 Rejoin TP2` | Idle dwell (`rejoin_dwell_ms`) -> `local -> joint` (`joins +1`, `epoch +1`, `lockstep_pair`) |
| `Ring Prefill Probe` *(opt-in)* | Long prompt on idle pair; checks `adaptive_cluster.last.prefill_ring`, TTFT / prompt `tok/s`, and clean idle release |

Invariants asserted:
- **0 weight reloads**: `worker_instance_id` unchanged on both ranks, `state_tx_bytes == 0`, and `serve startup stage=model_load` delta `== 0` in rank logs.
- **Matching `whole_drafter` on both ranks**: `/v1/capabilities` reports `dual_role: true`, identical `hy4_drafters`, `drafter_nextn_bytes`, and `drafter_dfly_bytes` on rank 0 and rank 1 (plus startup log parity when logs are supplied).
- **`usb4 integrity: clean`**: fails if any `REPAIRED` or non-clean `usb4 integrity:` line is present in rank logs (use `--require-usb4-clean` to require an explicit `clean` line, and `--check-sysfs` on Linux to inspect `/sys/class/net/thunderbolt*` counters).
- **Zero dispatch faults**: `refused_at_dispatch == 0` and `unverified_at_dispatch == 0`.

---

## 2. Cohort Step-Budget Breakdown (`bench_cohort_budget.py`)

Measures `fixed_ms`, `row_ms`, `ttft_ms` (`p50`/`p95`), pure-decode `tok/s`, wall-clock `tok/s`, and `ids_equal_all` across `C = 1, 2, 4, 8, 16, 32`.

Start workers with `STRIX_SERVE_RECEIPT=1` so `/api/status` exposes exact `cycle_ledger` sufficient statistics (`CycleLedger::fit`: `ms = fixed_ms + row_ms * rows + lane_ms * lanes`).

### 1x single-node sweep

```bash
python3 scripts/pair/bench_cohort_budget.py \
  --mode 1x \
  --url http://127.0.0.1:8080 \
  --concurrency 1,2,4,8,16,32 \
  --max-tokens 128 \
  --trials 3 \
  --strict-exact \
  --out budget_1x.json
```

### 2x DP2 sweep

```bash
python3 scripts/pair/bench_cohort_budget.py \
  --mode 2x-dp2 \
  --router http://127.0.0.1:8090 \
  --workers http://10.0.0.1:8080 http://10.0.0.2:8080 \
  --concurrency 1,2,4,8,16,32 \
  --max-tokens 128 \
  --trials 3 \
  --strict-exact \
  --out budget_2x_dp2.json
```

### Side-by-side 1x vs 2x DP2 comparison

```bash
python3 scripts/pair/bench_cohort_budget.py \
  --mode compare \
  --solo http://10.0.0.1:8081 \
  --router http://127.0.0.1:8090 \
  --workers http://10.0.0.1:8080 http://10.0.0.2:8080 \
  --concurrency 1,2,4,8,16,32 \
  --max-tokens 128 \
  --strict-exact \
  --out budget_compare.json
```

---

## 3. Hardware-Free Self-Test

```bash
python3 -m unittest scripts/pair/test_live_harness.py -v
```
