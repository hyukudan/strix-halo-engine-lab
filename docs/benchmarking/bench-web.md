# Web benchmark sidecar (`strix-bench-web`)

`strix-bench-web` is a loopback-only HTTP/SSE sidecar (`tools/bench/web/server.py`, standard-library Python only) that drives reproducible single-arm and paired ABBA benchmarks against a running Strix HTTP server and streams live progress to the server's `/dashboard` UI.

## Quick start

1. Start a Strix HTTP server (default target `http://127.0.0.1:8080`).
2. Start the benchmark sidecar on loopback:

```sh
python -m tools.bench.web.server --port 8099
```

(Script location: `tools/bench/web/server.py`. Optional flags: `--host 127.0.0.1`, `--target-url URL`, `--runs-dir DIR`, `--suite PATH`, `--token TOKEN`. Non-loopback bind addresses are refused.)

On startup, the sidecar prints its listening address and a ready-to-open dashboard URL containing the generated bearer token:

```text
strix-bench-web listening on http://127.0.0.1:8099
dashboard URL: http://127.0.0.1:8080/dashboard#bench&bench_token=<session-token>&bench_host=127.0.0.1:8099
```

3. Open `http://127.0.0.1:8080/dashboard` in a browser and select the **Benchmark** tab (served lazily from `GET /dashboard/bench.js` on both `ApiService` and `ReplicaProxy`). Point the tab at `127.0.0.1:8099` and paste the session token.

## Core suite (`suite_core_v1.json`)

The default suite is `tools/bench/web/suite_core_v1.json` (`core-v1`), containing nine neutral serving workloads:

- Single-turn: `code`, `edit`, `prose`, `summary`, `translation`, `reasoning` (`enable_thinking: true`), `json`
- Multi-turn cache reuse: `multi_turn` (`allow_cached: true`)
- Long-context sweep: `long_context`

## Run storage

Runs are stored outside the Git worktree (`tools/bench/web/store.py`):

- **Windows:** `%LOCALAPPDATA%\strix\bench\runs\<id>\`
- **Linux / macOS:** `~/.local/share/strix/bench/runs/<id>/` (or `$XDG_DATA_HOME/strix/bench/runs/<id>/`)

Each run directory holds:

- `samples.jsonl` — append-only per-sample records (survives cancellation or crash)
- `run.json` — atomically written run metadata and summary (`strix.bench_run.v1`)
- `label.json` — atomically written editable `{name, tags, notes}`

Secret keys (such as API keys or `Authorization` headers) are stripped before writing to disk.

## Effective configuration capture (`GET /v1/effective-config`)

Strix HTTP servers expose `GET /v1/effective-config` so benchmark runs and operators can record the exact runtime configuration alongside timings:

- **Authentication:** requires the API key (`Authorization: Bearer <key>` or `x-api-key: <key>`) when `--http-api-key-file` is configured.
- **Payload (`strix.effective_config`, version `1`):** combines `strix::envcfg::registered()` (`env`, with `value` and `set`) and `strix::levers::published()` (`levers`, with `value` and `source`), plus a merged `effective` map.

## Paired ABBA statistics (`tools/bench/web/stats.py`)

`tools/bench/web/stats.py` computes paired A/B verdicts using only the Python standard library (zero NumPy):

- **Schedule:** `abba_order(n_pairs)` alternates `(A, B)` and `(B, A)` across pairs to cancel linear thermal or clock drift (`MIN_PAIRS = 3`, `RECOMMENDED_PAIRS = 6`).
- **Test:** `paired_log_ratio_test()` runs a paired Student-*t* test over log-ratios with 95% confidence intervals, using an exact critical-value table for `df = 1..30` at `alpha = 0.05`, closed forms for `df = 1..2`, and a 4-term Cornish-Fisher expansion otherwise.
- **Verdicts:** four-way classification (`faster`, `slower`, `noise`, `insufficient`).
