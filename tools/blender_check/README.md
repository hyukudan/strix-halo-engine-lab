# `tools/blender_check/`

Run GLB preflight, validate jobs and check geometry on CPU using the CLI or
stdio MCP server. The fixtures need no external face assets.

**Autonomous repair is unavailable.** The bundled worker sets
`EVAL_AVAILABLE = False` and lacks native import, evaluation and export handlers.
The loop fails closed pending implementation and native end-to-end proof.
A clean diagnostic or passing controller tests cannot certify a repaired asset.

## Files

| File | Role |
|---|---|
| `job.schema.json` | JSON Schema describing asset, frame/axes, fixed cameras, references (`basis`), exposed controls, regions, contact pairs, limits, and budgets |
| `preflight.py` | Stdlib-only GLB integrity & safety check run **before** Blender sees the file |
| `checks.py` | Pure `numpy` geometry, topology, normal, morph, contact-pair, UV, silhouette, and landmark checks (no `bpy` import) |
| `job_validation.py` | Shared schema validation, unique identifiers and cross-reference checks |
| `defects.py` | Defect identity, measured excess and regression matching |
| `gate.py` | Pure five-rule accept/reject gate comparing candidate against baseline and current best |
| `check_glb.py` | Thin `bpy` CLI shell writing `report.json` |
| `make_fixtures.py` | Pure Python/numpy generator for the synthetic face + eyelid + eyeball test fixture and 8 seeded defect GLBs |
| `worker.py` | Warm JSON-lines Blender subprocess worker & parent supervisor (fd 1 redirect to stderr, stale-state rejection, recycle policy, timeout + Windows Job Object tree kill/restart) |
| `search.py` | Stdlib-only bounded coordinate/pattern inner numeric search (`<= 8` controls), memoized tiered eval cache (`T0`/`T1`/`T2`), and 2-eval finite-difference sensitivity hints |
| `llm.py` | Model-agnostic 3-transport LLM client (`schema`, `tools`, `json_text`), runtime schema generator (server-allowed keywords only), strict validator, 1 repair attempt, and compact `< 1.5 KB` feedback formatter |
| `loop.py` | Outer iterative controller (`max_turns` 3..6, stops after 2 non-accepts, stateless prompt rebuild, JSONL attempts log, fresh-process certification hook) |
| `run_loop.py` | Repair CLI with job, asset and worker availability checks |
| `mcp_server.py` | Stdlib-only newline-delimited JSON-RPC 2.0 stdio MCP server exposing `blender_validate_job`, `blender_preflight`, and `blender_check_glb` |

## Frames and units

- **Units:** metres (`m`) everywhere in geometry and bounds; penetration depth is reported in millimetres (`mm`); image-space errors are reported in pixels (`px`).
- **glTF frame (`gltf_y_up`):** right-handed, **`+Y` up**, **`+Z` forward** (face looking toward `+Z`).
- **Blender frame (`blender_z_up`):** right-handed, **`+Z` up**, **`-Y` forward** (applied automatically by Blender's glTF importer).
- Every `report.json` explicitly records `"frame"` and `"units"`.

## Checker exit codes (`check_glb.py`)

| Code | Meaning |
|---:|---|
| `0` | Pass: preflight passed, evaluation completed, zero violations |
| `1` | Fail: preflight rejected the file, or one or more violations were reported |
| `2` | Error: invalid CLI arguments, handled I/O error, import error, or incomplete evaluation |

Check report freshness and completeness as well as the exit code. With
`--python-exit-code 1`, an uncaught exception can also produce exit 1.

## Basis rules (`measured` | `observed` | `estimated`)

Metric sources have three meanings.

- **`measured`**: computed directly from the mesh geometry for the given file and tolerance.
- **`observed`**: compared against a real reference (user-supplied image or human-confirmed landmark).
- **`estimated`**: derived from a template prior, generated profile, model-placed landmark, or hidden depth.

The schema can describe cameras and references. The checker has no reference
mask loader or 3D landmark binding. MCP refuses nonempty references for native
checks. A geometry report alone does not supply the observations for acceptance.

## Candidate acceptance (`gate.decide`)

`decide(baseline, best, candidate, policy=None)` returns `decision: "accept"`
only when all five entries in `lines` are true. Otherwise it returns
`decision: "reject"` with `reasons`. The result also reports defect regressions,
objective values, gain, minimum gain and trades.

1. **`valid`** requires all three reports to declare `valid: true`, with
   `ok` true and `incomplete` false if present. They must share a nonblank
   `topology_id`, each supply a list of violation objects and have the same
   nonempty set of named `observed` terms with finite numeric values. All
   observation metadata except values must match, as must report-level
   `unit`, `units`, `sample`, `samples` and `sample_ids` when supplied.
   Unit names must be nonblank. Omitted units imply dimensionless values.
   The gate ignores `estimated` terms and rejects other bases in `terms`,
   including `measured`. Callers establish control bounds and topology IDs.
2. **`no_new`** compares the candidate independently with baseline and best.
   Group by `(code, object, region, morph, sample or value)` and match largest
   measured excess first. Any unmatched or worse occurrence fails.
3. **`material`** requires finite weighted sums J of observed values and a
   finite gain `J(best) - J(candidate)` both strictly positive and at least
   `min_gain` (default 0.01). Policy `weights` may only name observed terms
   and must be finite and positive. Unspecified weights default to 1.
4. **`no_trade`** requires each observed candidate value minus its best value
   to be finite and at most `trade_tol` (default 0). Both policy thresholds
   must be finite and nonnegative.
5. **`complete`** requires `complete: true` and a nonempty `checks_run` map
   in every report. Every check must have a nonblank name and status `ok`.
   Every report must include all baseline checks and policy `required_checks`
   (a list or tuple of nonblank names, empty by default).

The controller uses a separate `loop.evaluate_gate`. It checks candidate
status and finite score, defect regressions against both references, gain
when the best score is finite and configured tolerances for shared terms.
It does not enforce the full three-report evidence contract above.

## Usage

### Generate synthetic fixtures
```bash
python tools/blender_check/make_fixtures.py --out ./blender_fixtures
```

### Run stdlib preflight (no Blender)
```bash
python tools/blender_check/preflight.py ./blender_fixtures/clean.glb
```

### Run headless Blender CLI (CPU-only)
```bash
blender --background --factory-startup --disable-autoexec --offline-mode \
  --python-exit-code 1 \
  --python tools/blender_check/check_glb.py -- \
  --glb ./blender_fixtures/clean.glb \
  --job ./blender_fixtures/job.json \
  --out ./blender_fixtures/report.json
```

### Run tests

From the repository root with NumPy installed, run

```bash
python -B -m unittest discover -s tests -p "blender_check*tests.py"
```

Discovery covers nine modules under `tests/`.

- `blender_check_gate_search_tests.py`
- `blender_check_geom_tests.py`
- `blender_check_glb_tests.py`
- `blender_check_loop_llm_tests.py`
- `blender_check_mcp_tests.py`
- `blender_check_p1_tests.py`
- `blender_check_preflight_tests.py`
- `blender_check_tests.py`
- `blender_check_worker_tests.py`

Set `STRIX_BLENDER_NATIVE_TESTS=1` before discovery to enable both CPU Blender
tests. Otherwise both skip. With opt-in, missing Blender fails setup. The tests
look on PATH and in the default Windows Blender 5.1 and 5.0 installations.
They require the expected exit code, a complete `blender_z_up` report and the
exact multiset of violation codes. Clean, ordinary cube and reflected cube
fixtures expect none. The hole expects `boundary_edges` and `open_shell` once
each. These tests cover import and cube export, leaving repair unverified.

## Repair components (experimental)

The controller, bounded search and LLM client can be tested independently.
The client implements three request formats.

| Transport | Request shape | Notes |
|---|---|---|
| `schema` | `response_format: {"type": "json_schema", ...}` (no `tools`) | Uses only server-allowed JSON Schema keywords (`anyOf`, `const`, `enum`, `additionalProperties`, `type`, `required`, `properties`, `items`, `minItems`, `maxItems`) |
| `tools` | OpenAI function `tools` (no `strict`, no `tool_choice`, no `response_format`) | One tool per op (`step_controls`, `optimize`, `inspect`, `finish`) |
| `json_text` | Single stateless user string message | Works with text-only endpoints (e.g. Nano-95B) |

Every reply is strictly validated against the runtime job schema with at most 1
repair attempt (truncated `finish_reason == "length"` replies are never repaired).
Feedback sent back to the LLM is kept strictly under `1.5 KB` with no vertex/face
indices.

### Repair CLI availability check

With otherwise valid inputs, this example exits 2 at the worker availability
check before any model request.
```bash
python tools/blender_check/run_loop.py \
  --glb "path/to/clean.glb" \
  --job "path/to/job.json" \
  --out "path/to/loop_result.json" \
  --endpoint "http://127.0.0.1:8080/v1/chat/completions" \
  --model "local" \
  --transport "schema" \
  --max-turns 6 \
  --attempts-log "path/to/attempts.jsonl"
```

Environment variables:
- `STRIX_BLENDER_API_KEY`: optional bearer token for an approved endpoint.
- `STRIX_BLENDER_API_ENDPOINT`: pin the full URL including the request path
  exactly as passed to `--endpoint`. The default is the URL shown above.
  The CLI omits the key on any mismatch, even for an allowed host.
- `STRIX_BLENDER_API_KEY_ORIGIN`: required to send the key. Set it to the exact
  endpoint origin (scheme, host and port), without a request path.
- `STRIX_BLENDER_ALLOWED_HOSTS`: optional comma-separated non-loopback endpoint host allowlist.
- `STRIX_BLENDER_BIN`: operator-controlled absolute path to the Blender executable.
  The CLI refuses caller-supplied executable paths.

## MCP Server (`mcp_server.py`)

Run `python -B tools/blender_check/mcp_server.py` with a trusted local client and
trusted, stable inputs only. The operator sets these values before startup.

- `STRIX_BLENDER_JOB_ROOT` must name an existing absolute local directory dedicated
  to this client's disposable jobs. Keep it separate from scripts, installations,
  secrets and unrelated files. The client can replace JSON files there. Keep
  ancestors and files protected against concurrent modification. Use a local
  filesystem without network mounts, links, junctions or hard-linked files.
- `STRIX_BLENDER_BIN` must name an absolute local `blender` or `blender.exe`
  outside the root for native checks. Protect that installation and the server
  code from client writes. MCP never searches PATH or accepts a binary override.
  Leave this unset for validation and preflight only.

Use distinct paths relative to the root or absolute paths inside it. Each path
has a 4,096-character limit. Parent directories must exist. Traversal, device
names, network paths and alternate streams are refused.

| Tool | Arguments | Outcome |
|---|---|---|
| `blender_validate_job` | `job_path` | Validates the version 1.0 specification without opening Blender or checking asset contents |
| `blender_preflight` | `glb_path`, optional `job_path` | Checks the GLB with the supplied limits and optional SHA-256 |
| `blender_check_glb` | `glb_path`, `job_path`, `out_path` | Runs preflight and a CPU diagnostic. Requires a JSON output filename. Refuses nonempty visual references |

The explicit `glb_path` selects the asset. MCP also requires
`asset.path` to resolve safely inside the job root under the same path rules.
Optional `asset.sha256` contains 64 hexadecimal digits. The schema accepts
uppercase and lowercase. Preflight and MCP normalize to lowercase for comparison.
Supply lowercase for compatibility with `run_loop.py`, which currently compares
the supplied string directly with the lowercase digest.

[Job schema](job.schema.json) limits include eight controls with distinct names,
positive steps and in-range `init` (defaults to zero), and 3–6 turns when specified.
Invalid specifications return `invalid_job` with a field. Repair is hidden.
Direct `blender_run_loop` calls return `worker_eval_unavailable` without launching
a worker or accessing an attempts log.

### Stdio handshake

Send one UTF-8 JSON object per line, terminated by LF or CRLF, without headers.
Wait for the initialize reply before sending the initialized notification.
Use unique integer or string request IDs and object parameters. Omit the ID
only for notifications. Keep stdin open until outstanding calls have replied.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"local","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"blender_check_glb","arguments":{"glb_path":"asset.glb","job_path":"job.json","out_path":"report.json"}}}
```

Frames excluding line endings and job files are limited to 1 MiB each.
Checker reports are limited to 16 MiB. All three require finite JSON, unique
object keys and at most 64 nested containers. A malformed frame gets a parse
error and the reader continues at the next line.

One tool call runs at a time. Ping can reply while it runs. Cancel request 3
with `{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":3}}`.
EOF also cancels active work. The server checks a 180-second deadline, shortened
by `budgets.timeout_s` when supplied. In-process preflight can finish its current
scan before noticing cancellation. Cancellation or expiry before the atomic
commit prevents publication.

Read the JSON in `result.content[0].text`. A complete valid diagnostic with zero
violations requires exit 0. Measured violations require exit 1 and return
`ok: false` with `isError: false`. Up to eight violations appear in the reply.
Only a consistent, fresh report replaces the destination. A preflight rejection
leaves it untouched. Missing evidence, contradictory counts or abnormal exits
produce tool errors. These diagnostics do not certify assets or isolate native code.

## Safety

`preflight.py` runs before Blender imports any file:

- Accepts `.glb` only (never `.blend` or external `.gltf`).
- Requires embedded BIN data only. All URIs, including `data:` URIs, are rejected.
- Validates magic, length, JSON chunk size, bufferView/accessor bounds, NaN/Inf, index range, and vertex/triangle/texture/morph limits.
