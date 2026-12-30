# `tools/blender_check/`

Deterministic, CPU-only GLB geometry checker and baseline-relative gate (P0a + P0b).
No LLM calls, no GPU dependency, and no external face-asset dependencies.

## Files

| File | Role |
|---|---|
| `job.schema.json` | JSON Schema describing asset, frame/axes, fixed cameras, references (`basis`), exposed controls, regions, contact pairs, limits, and budgets |
| `preflight.py` | Stdlib-only GLB integrity & safety check run **before** Blender sees the file |
| `checks.py` | Pure `numpy` geometry, topology, normal, morph, contact-pair, UV, silhouette, and landmark checks (no `bpy` import) |
| `gate.py` | Pure 5-line accept/reject gate comparing candidate against baseline and current best |
| `check_glb.py` | Thin `bpy` CLI shell writing `report.json` |
| `make_fixtures.py` | Pure Python/numpy generator for the synthetic face + eyelid + eyeball test fixture and 8 seeded defect GLBs |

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
```

## Safety

`preflight.py` runs before Blender imports any file:

- Accepts `.glb` only (never `.blend` or external `.gltf`).
- Rejects any `uri` that is not a `data:` URI (prevents local file reads).
- Validates magic, length, JSON chunk size, bufferView/accessor bounds, NaN/Inf, index range, and vertex/triangle/texture/morph limits.
