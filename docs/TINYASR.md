# TinyASR (Zipformer2 Transducer)

TinyASR brings Telegram's compact Zipformer2 Transducer speech-to-text model into
`strix-halo-engine-lab` with a modular CPU/HIP/CUDA build, a standalone CLI
(`strix-tinyasr-run`), and an OpenAI-compatible HTTP server (`strix-tinyasr-serve`).

## Architecture

```
WAV / PCM16 (any rate)
  -> Downmix + resample to 16 kHz mono
  -> VAD segmentation (enabled by default; --no-vad to bypass)
  -> Acoustic frontend (log-Mel fbank)
  -> Zipformer2 encoder (multi-scale downsampling stack)
  -> Transducer prediction network (decoder) + joiner
  -> Greedy / beam search decode (--beam N, default 4)
  -> Output formatter (text | json | srt | vtt)
```

### Two-pass streaming design

TinyASR supports three decoding modes via `--mode`:

- **`stream`**: Low-latency chunked Zipformer2 inference (`--chunk-ms`, default `320`), emitting incremental hypotheses as audio arrives.
- **`batch`**: Offline full-utterance pass for maximum accuracy on pre-recorded files.
- **`two-pass`** *(default)*: Runs the low-latency streaming pass during active speech and triggers a full-context rescoring/refinement pass on VAD endpoint boundaries, combining responsive partials with cleaner final text and timestamps.

## Model Downloads

Weights and token vocabularies are published upstream:

- **TelegramMessenger/TinyASR**: https://github.com/TelegramMessenger/TinyASR
- **dkaraush/tinyasr**: https://github.com/dkaraush/tinyasr

Pass the downloaded safetensors file or packed model directory via `--model` and the vocabulary file via `--tokens`.

## Building

TinyASR is packaged as a standalone CMake fragment (`cmake/tinyasr.cmake`):

```cmake
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/tinyasr.cmake")
```

Options:

| Option | Default | Description |
| --- | --- | --- |
| `STRIX_BUILD_TINYASR` | `ON` | Build `strix-tinyasr-run`, `strix-tinyasr-serve`, and tests |
| `STRIX_TINYASR_ENABLE_HIP` | Auto | Enable HIP backend when `STRIX_ENABLE_HIP` / HIP compiler is active |
| `STRIX_TINYASR_ENABLE_CUDA` | Auto | Enable CUDA backend when `STRIX_ENABLE_CUDA` / CUDA compiler is active |

Targets exposed by `cmake/tinyasr.cmake`:

- `strix_tinyasr_core`
- `strix_tinyasr_hip` (when HIP enabled and sources present)
- `strix_tinyasr_cuda` (when CUDA enabled and sources present)
- `strix-tinyasr-run`
- `strix-tinyasr-serve`
- CTest: `strix-tinyasr-run-self-test`, `strix-tinyasr-serve-self-test`

## CLI Usage (`strix-tinyasr-run`)

```bash
# Built-in synthetic smoke check (no model weights required)
strix-tinyasr-run --self-test --format json --timestamps

# Transcribe a WAV file with two-pass decoding and SRT subtitles
strix-tinyasr-run \
  --model /path/to/tinyasr.safetensors \
  --tokens /path/to/tokens.txt \
  --audio sample.wav \
  --mode two-pass \
  --backend auto \
  --beam 4 \
  --format srt \
  --language en
```

Key flags:

- `--model <path>` — safetensors file or pack directory
- `--tokens <tokens.txt>` — token vocabulary file
- `--audio <file.wav>` — input WAV (PCM 16/24/32 or IEEE float32)
- `--mode stream|batch|two-pass` (default: `two-pass`)
- `--backend auto|cpu|hip|cuda` (default: `auto`)
- `--beam <N>` (default: `4`)
- `--format text|json|srt|vtt` (default: `text`)
- `--timestamps` — include timestamps in `text` output
- `--language <code>` — optional language hint
- `--vad` / `--no-vad` — toggle VAD segmentation (default: enabled)
- `--self-test` — run synthetic WAV/resample/VAD/formatter smoke check

## HTTP Server (`strix-tinyasr-serve`)

Start the server:

```bash
strix-tinyasr-serve \
  --host 127.0.0.1 \
  --port 8080 \
  --model /path/to/tinyasr.safetensors \
  --tokens /path/to/tokens.txt \
  --mode two-pass \
  --backend auto
```

### Endpoints

- **`GET /health`** — returns service status, active mode, resolved backend, and whether `strix_tinyasr_core` is linked.
- **`GET /v1/models`** — OpenAI-compatible model list reporting `tinyasr`.
- **`POST /v1/audio/transcriptions`** — OpenAI-compatible transcription endpoint accepting:
  - `multipart/form-data` (`file` field containing WAV/PCM bytes, optional `language`, `mode`, `beam`)
  - `application/json` (`{"audio_path": "...", "language": "en", "mode": "two-pass", "beam": 4}`)
  - raw `audio/wav` or `int16` little-endian PCM request body (optional `?language=...&sample_rate=16000`)

Response format:

```json
{
  "text": "transcribed text",
  "language": "en",
  "segments": [
    { "id": 0, "start": 0.0, "end": 1.25, "text": "transcribed text" }
  ]
}
```

Examples:

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl -X POST http://127.0.0.1:8080/v1/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "language=en"
```

## Backends

- **`auto`** *(default)*: prefers `hip` when compiled in, then `cuda`, otherwise falls back to `cpu`.
- **`cpu`**: portable reference path for validation, CI, and host-only builds.
- **`hip`**: ROCm backend targeting AMD Strix Halo (`gfx1151`) and RDNA/CDNA GPUs (`src/tinyasr/hip/`).
- **`cuda`**: CUDA backend targeting NVIDIA GPUs (`src/tinyasr/cuda/`).
