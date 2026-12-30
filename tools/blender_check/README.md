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
| `mcp_server.py` | Stdlib-only newline-delimited JSON-RPC 2.0 stdio MCP server exposing `blender_preflight`, `blender_check_glb`, and `blender_run_loop` |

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
2. **`no_new`**: `violations(candidate) - violations(baseline)` is empty, keyed by `(check, region, morph, value)`.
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
- `STRIX_BLENDER_API_KEY`: optional bearer token sent only to loopback or allowlisted hosts.
- `STRIX_BLENDER_ALLOWED_HOSTS`: optional comma-separated non-loopback endpoint host allowlist.
- `STRIX_BLENDER_BIN`: optional default Blender executable path (also used when `--blender` is omitted).

Optional: pass `--blender "/path/to/blender"` (basename must be `blender` or `blender.exe`)
if Blender is not on `PATH`.

> **Note:** Until a mesh-mutating `eval` / `export_glb` handler is wired into `worker.py`,
> `run_loop.py` fails closed with exit code `2` rather than silently reusing baseline scores.

## MCP Server (`mcp_server.py`)

`mcp_server.py` is a stdlib-only newline-delimited JSON-RPC 2.0 stdio server
exposing three tools:

- `blender_preflight` — stdlib GLB integrity & safety check (no Blender)
- `blender_check_glb` — headless CPU-only Blender `check_glb.py` evaluation
- `blender_run_loop` — iterative P1 loop via `run_loop.py`

### Example MCP client configuration
```json
{
  "mcpServers": {
    "blender-check": {
      "command": "python",
      "args": ["tools/blender_check/mcp_server.py"],
      "env": {
        "CUDA_VISIBLE_DEVICES": "-1",
        "HIP_VISIBLE_DEVICES": "-1"
      }
    }
  }
}
```

## Safety

`preflight.py` runs before Blender imports any file:

- Accepts `.glb` only (never `.blend` or external `.gltf`).
- Rejects any `uri` that is not a `data:` URI (prevents local file reads).
- Validates magic, length, JSON chunk size, bufferView/accessor bounds, NaN/Inf, index range, and vertex/triangle/texture/morph limits.
