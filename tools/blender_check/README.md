# `tools/blender_check/`

Deterministic, CPU-only GLB geometry checker, baseline-relative gate, warm worker,
3-transport iterative LLM loop, CLI entry point, and stdio MCP server (P0a + P0b + P1a + P1b).
No GPU dependency and no external face-asset dependencies.

## Files

| File | Role |
|---|---|
| `job.schema.json` | JSON Schema describing asset, frame/axes, fixed cameras, references (`basis`), exposed controls, regions, contact pairs, limits, and budgets |
| `preflight.py` | Stdlib-only GLB integrity & safety check run **before** Blender sees the file |
| `checks.py` | Pure `numpy` geometry, topology, normal, morph, contact-pair, UV, silhouette, and landmark checks (no `bpy` import) |
| `gate.py` | Pure 5-line accept/reject gate comparing candidate against baseline and current best |
| `check_glb.py` | Thin `bpy` CLI shell writing `report.json` |
| `make_fixtures.py` | Pure Python/numpy generator for the synthetic face + eyelid + eyeball test fixture and 8 seeded defect GLBs |
| `worker.py` | Warm JSON-lines Blender subprocess worker & parent supervisor (fd 1 redirect to stderr, stale-state rejection, recycle policy, timeout + Windows Job Object tree kill/restart) |
| `search.py` | Stdlib-only bounded coordinate/pattern inner numeric search (`<= 8` controls), memoized tiered eval cache (`T0`/`T1`/`T2`), and 2-eval finite-difference sensitivity hints |
| `llm.py` | Model-agnostic 3-transport LLM client (`schema`, `tools`, `json_text`), runtime schema generator (server-allowed keywords only), strict validator, 1 repair attempt, and compact `< 1.5 KB` feedback formatter |
| `loop.py` | Outer iterative controller (`max_turns` 3..6, stops after 2 non-accepts, stateless prompt rebuild, JSONL attempts log, fresh-process certification hook) |
| `run_loop.py` | Single stdlib-only CLI entry point tying `worker.py` + `llm.py` + `loop.py` together against any OpenAI-compatible `strix serve` URL |
| `mcp_server.py` | Stdlib-only newline-delimited JSON-RPC 2.0 stdio MCP server exposing `blender_validate_job`, `blender_preflight`, and `blender_check_glb` |

## Frames and units

- **Units:** metres (`m`) everywhere in geometry and bounds; penetration depth is reported in millimetres (`mm`); image-space errors are reported in pixels (`px`).
- **glTF frame (`gltf_y_up`):** right-handed, **`+Y` up**, **`+Z` forward** (face looking toward `+Z`).
- **Blender frame (`blender_z_up`):** right-handed, **`+Z` up**, **`-Y` forward** (applied automatically by Blender's glTF importer).
- Every `report.json` explicitly records `"frame"` and `"units"`.

## Exit codes

| Code | Meaning |
|---:|---|
| `0` | Pass: preflight passed, evaluation completed, zero violations |
| `1` | Fail: preflight rejected the file, or one or more violations were reported |
| `2` | Error: invalid CLI arguments, I/O error, import error, or incomplete evaluation |

## Basis rules (`measured` | `observed` | `estimated`)

Every numeric metric carries a `basis`:

- **`measured`**: computed directly from the mesh geometry for the given file and tolerance.
- **`observed`**: compared against a real reference (user-supplied image or human-confirmed landmark).
- **`estimated`**: derived from a template prior, generated profile, model-placed landmark, or hidden depth.

The gate enforces:

1. `estimated` terms **cannot justify an accept alone**.
2. `estimated` improvements **cannot offset a worse `observed` term**.
3. Objective `J` is computed strictly over `observed` terms.

## Gate rules (`gate.py`)

A candidate is accepted only if all five lines hold:

1. **`valid`**: finite values, controls in range, same vertex/face identity as baseline.
2. **`no_new`**: Reject new, more frequent or more severe defects against both baseline and best. Match by `(code, object, region, morph, sample or value)`.
3. **`material`**: `J(best) - J(candidate) >= min_gain` (observed terms only).
4. **`no_trade`**: no single observed view, region, or landmark group worsens beyond `trade_tol`.
5. **`complete`**: every required check ran (`not_run` or `error` is never a pass).

## Usage

### Generate synthetic fixtures
```bash
python tools/blender_check/make_fixtures.py --out D:\tmp\blender_fixtures
```

### Run stdlib preflight (no Blender)
```bash
python tools/blender_check/preflight.py D:\tmp\blender_fixtures\clean.glb
```

### Run headless Blender CLI (CPU-only)
```bash
blender --background --factory-startup --disable-autoexec --offline-mode \
  --python-exit-code 1 \
  --python tools/blender_check/check_glb.py -- \
  --glb D:\tmp\blender_fixtures\clean.glb \
  --job D:\tmp\blender_fixtures\job.json \
  --out D:\tmp\blender_fixtures\report.json
```

### Run test suite (works with or without Blender)
```bash
python tests/blender_check_tests.py
python tests/blender_check_p1_tests.py
python tests/blender_check_mcp_tests.py
```

## P1a + P1b: Warm Worker, 3 Transports & Iterative Loop

The outer loop (`loop.py`) drives a warm CPU-only Blender subprocess (`worker.py`)
and a bounded inner numeric search (`search.py`) using one of three model-agnostic
LLM transports (`llm.py`):

| Transport | Request shape | Notes |
|---|---|---|
| `schema` | `response_format: {"type": "json_schema", ...}` (no `tools`) | Uses only server-allowed JSON Schema keywords (`anyOf`, `const`, `enum`, `additionalProperties`, `type`, `required`, `properties`, `items`, `minItems`, `maxItems`) |
| `tools` | OpenAI function `tools` (no `strict`, no `tool_choice`, no `response_format`) | One tool per op (`step_controls`, `optimize`, `inspect`, `finish`) |
| `json_text` | Single stateless user string message | Works with text-only endpoints (e.g. Nano-95B) |

Every reply is strictly validated against the runtime job schema with at most 1
repair attempt (truncated `finish_reason == "length"` replies are never repaired).
Feedback sent back to the LLM is kept strictly under `1.5 KB` with no vertex/face
indices.

### Run `run_loop.py`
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
- `STRIX_BLENDER_API_KEY_ORIGIN`: required to send the key. Set it to the exact
  endpoint origin (scheme, host and port), without a request path.
- `STRIX_BLENDER_ALLOWED_HOSTS`: optional comma-separated non-loopback endpoint host allowlist.
- `STRIX_BLENDER_BIN`: operator-controlled absolute path to the Blender executable.
  The CLI refuses caller-supplied executable paths.

The bundled worker lacks real evaluation and export. The loop exits with code 2
when evaluation is unavailable.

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

The explicit `glb_path` selects the asset. `asset.path` is descriptive.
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
