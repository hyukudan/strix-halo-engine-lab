# Strix Halo engine lab

[English](README.md) · [Español](README.es.md)

Strix ejecuta inferencia local en AMD Strix Halo, desde un equipo hasta un par por USB4.
Ofrece generación por CLI, HTTP compatible con OpenAI y rutas CUDA para algunos modelos.

[Modelos](#models) · [Inicio rápido](#inicio-rápido) · [HTTP](#servidor-http) ·
[Rendimiento](#results) · [Documentación](#documentación)

<a id="models"></a>

## Qué puedes ejecutar

<a id="hardware"></a>
<a id="discrete-gpu"></a>

### Hardware

- **AMD Strix Halo** (`gfx1151`), Linux y ROCm/HIP. Las mediciones usan Ryzen AI Max+ 395
  con Radeon 8060S y 128 GiB por nodo. Un par USB4 puede repartir un modelo o ejecutar réplicas.
- **NVIDIA RTX** con CUDA en rutas seleccionadas, incluida la RTX PRO 6000 (96 GB). Una sola GPU discreta
  funciona de forma implícita sin necesitar `devices.toml` ni un UUID de dispositivo; consulta los requisitos de
  backend y archivos en la [guía de GPU discreta](docs/discrete-gpu.es.md).
- **Metal** está en fase de referencia y admite solo compilación. Consulta la [matriz de soporte](docs/support-matrix.md)
  para ver la disponibilidad, la validación y el empaquetado de cada ruta.

### Catálogo de modelos

| Modelo y guía de configuración | Dispositivos | Generación y servicio |
| --- | --- | --- |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | Nodo o par Strix | CLI, HTTP con MTP, réplicas HTTP y prefill en par |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | Nodo o par Strix, RTX | CLI y HTTP con archivos específicos de la ruta |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | Nodo o par Strix, RTX | CLI y HTTP denso en cohorte |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) ([1214 `rot-lut` S2](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1214-strix-rotlut-S2) · [1214 `K2+K1` 74 GiB](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1214-strix-k2k1-74g)) | Nodo o par Strix, RTX independiente | CLI/HTTP en un nodo y en par, CLI y proceso persistente en RTX |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par Strix | CLI y HTTP en cohorte |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par Strix | CLI y HTTP en cohorte |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | Par Strix | CLI y HTTP |
| [Hy4-flash](docs/models/hy4-flash/README.es.md#cómo-ejecutarlo) | Nodo o par Strix | CLI, HTTP en un nodo, HTTP por capas y HTTP TP2 con un slot |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Nodo Strix o RTX, réplicas | CLI y HTTP |
| [Inkling 2 Small](docs/models/inkling2-small/README.md) | Host | Inspección del checkpoint |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | Nodo Strix, prefill opcional en par | CLI y HTTP en un nodo |
| Nemotron-Labs-Cascade-3-30B-A3B (`31.6B/3B`) | Nodo o par Strix TP2, RTX | CLI (`bf16`/`fp16`/`q8_0`/`int4`/`FP8`/`NVFP4`), `--moe-iu4-turbo` / `--iu4-dense-turbo` |
| [MiniMax H3](docs/models/minimax-h3/README.es.md) y [H3-Image](docs/models/minimax-h3/image-pair.md) | Nodo o par Strix, RTX (`sm_120a`) | Generación de audio, vídeo e imágenes (`strix-h3-image`, `strix-h3-image-cuda`) |

Hy4 HTTP `--tp2` usa un proceso por rank y un slot de servicio. El PR #1473 fusionado habilita
MTP exacto cuando el paquete lo admite. Usa `--no-mtp` o `STRIX_HY4_TP_SERVE_SPEC=0`
para servir en TP2 solo con el modelo objetivo. Consulta el [arranque y las restricciones de TP2](docs/models/hy4-flash/README.md#pair-launch).

## Inicio rápido

### 1. Instalar o compilar

Para paquetes precompilados en Linux (`.deb` / `.rpm` / `.tar.gz`) y Windows CUDA, además del acceso a la GPU
(`/dev/kfd`, `/dev/dri`), sigue la [guía de instalación](docs/install.es.md). En los paquetes Linux, la CLI `strix`
se incluye en `strix-core` (sin requerir `python3-numpy`), `/etc/strix/serve.toml` usa claves planas en la raíz
compatibles con `strix-serve --serve-config`, y la unidad `strix.service` por defecto lee `/etc/strix/strix.env`.
Para compilar desde código en un nodo Strix Halo con Linux (ROCm/HIP, CMake 3.24+, compilador C++20, Ninja y
cabeceras de OpenSSL):

```bash
git clone https://github.com/hyukudan/strix-halo-engine-lab.git
cd strix-halo-engine-lab
export ROCM_PREFIX=/opt/rocm/core-10.1
export PATH="$ROCM_PREFIX/bin:$PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER="$ROCM_PREFIX/bin/amdclang++" \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON -DSTRIX_USE_OPENSSL_SHA256=ON \
  -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON
ninja -C build strix-tokenize strix-hip-decode-token strix strix-serve
```

Comprueba el entorno de dispositivo y el catálogo de modelos registrados antes de cargar pesos:

```bash
./build/strix doctor
./build/strix models list
```

### 2. Preparar pesos (ejemplo Qwen4-35B-A3B)

Si ya tienes `qwen4-35b-a3b-q4_k.gguf` convertido y su sidecar `MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf`, salta
directamente al [paso 3](#servidor-http). En caso contrario, despliega los pasos de conversión (requieren Python 3,
NumPy y la CLI `hf` de Hugging Face):

<details>
<summary>Construir el GGUF y el sidecar MTP de Qwen4-35B-A3B desde el checkpoint BF16</summary>

Descarga la versión BF16 en la revisión usada por las pruebas de conversión. Con `--plan-only` puedes comprobar los
tamaños antes de escribir el GGUF.

```bash
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir HF_DIR
python3 tools/qwen4/convert.py HF_DIR qwen4-35b-a3b-q4_k.gguf --pack q4_k --plan-only
python3 tools/qwen4/convert.py HF_DIR qwen4-35b-a3b-q4_k.gguf --pack q4_k
```

El MTP automático requiere el sidecar **qwen4-1207** en `MTP/` junto al GGUF. Genera una plantilla Q8_0
del checkpoint y reordena los pesos publicados con la verificación de tensores compartidos. El motor
comprueba el tamaño y el SHA-256 de la [identidad registrada](include/strix/qwen35/mtp/mtp_draft_profiles.hpp).

```bash
python3 tools/qwen4/convert.py HF_DIR unused.gguf --pack q8_0 --mtp-only --mtp-out mtp-template.gguf
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir upstream-drafter
mkdir -p MTP
python3 tools/qwen4/mtp_relayout.py upstream-drafter/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf mtp-template.gguf \
  MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf --target qwen4-35b-a3b-q4_k.gguf
printf '%s  %s\n' ba542b5c2c3e7809faf292d334530c95cfff6e5ebf9cd3eecdea1302df874822 \
  MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf | sha256sum -c -
```

</details>

<a id="servidor-http"></a>

### 3. Servir por HTTP y abrir el Dashboard Web

Arranca el servidor HTTP compatible con OpenAI y Ollama con el shell unificado `strix-serve` (o `strix serve`).
Cada servidor HTTP de modelo y `strix-router` sirve un **Dashboard Web** autocontenido sin dependencias externas en
`http://127.0.0.1:8080/` (y `/dashboard`) con tok/s en vivo, TTFT, memoria UMA/VRAM, ocupación de slots, aceptación
del borrador, transporte multi-nodo y un chat de prueba interactivo.

Para Qwen4 en un nodo con MTP por bloques, proporciona un `calibration.txt` en texto plano con al menos 17 tokens al
arrancar (`--prompt-ids` acepta tanto tokens separados por comas `1,2,3` como por espacios `1 2 3`):

**Terminal 1 · Servidor**

```bash
./build/strix-tokenize qwen4-35b-a3b-q4_k.gguf plain calibration.txt > calibration.ids
./build/strix-serve --model qwen4-35b-a3b --backend hip \
  --asset qwen4-35b-a3b-q4_k.gguf --bind 127.0.0.1 --port 8080 \
  -- --prompt-ids calibration.ids --generate 64
```

**Terminal 2 · Cliente / Dashboard**, cuando el servidor esté escuchando:

```bash
# Abre http://127.0.0.1:8080/ en el navegador para el Dashboard Web en vivo, o consulta la API:
curl --fail-with-body http://127.0.0.1:8080/api/status?detail=1
curl --fail-with-body http://127.0.0.1:8080/v1/capabilities
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

El servidor tokeniza cada petición y aplica la plantilla de chat. Consulta la
[API HTTP y los campos de petición](docs/engine/serving/serving.md#chat-requests).

### Generación puntual por CLI

Guarda el prompt en `prompt.txt`. El comando sin borrador funciona sin sidecar; quita `--no-mtp` (con al menos 17 IDs)
para usar el borrador instalado.

```bash
./build/strix-tokenize qwen4-35b-a3b-q4_k.gguf plain prompt.txt > prompt.ids
./build/strix run qwen4-35b-a3b --backend hip --asset qwen4-35b-a3b-q4_k.gguf \
  -- --prompt-ids prompt.ids --generate 64 --no-mtp
```

## Perfiles de ejecución

| Perfil | Selección |
| --- | --- |
| `exact` | Referencia bit a bit del motor. Hy4 llama BASE a su referencia en dispositivo. |
| `fast` | Opciones validadas que mejoran el rendimiento en el régimen admitido. |
| `turbo` | FAST más las opciones que superan la prueba TURBO y mejoran FAST en su régimen. |
| `quality` | Modo de calidad opcional definido por el modelo. El resolver compartido añade la profundidad declarada a una base EXACT o FAST. Algunas herramientas nativas ofrecen un paquete de calidad propio. |

Tanto `fast` como `turbo` solo activan optimizaciones que alteran bits tras superar `gate v2` sobre texto reservado
frente a la referencia `exact` del mismo motor (y un nulo de orden de evaluación). Consulta
[docs/methodology.es.md](docs/methodology.es.md) para las reglas completas de clases y ventanas.

| Umbral base de Gate v2 (frente a `exact`) | `fast` | `turbo` |
| --- | ---: | ---: |
| Divergencia KL (máx.) | `0.02` | `0.12` |
| Coincidencia Top-1 (mín.) | `93%` | `85%` |
| ΔNLL frente a `exact` (máx., nats/token) | `0.01` | `0.06` |
| Ratio de cambio de ruta MoE frente al nulo (máx.) | `1.5×` | `3.0×` |

El ajuste TOML se aplica cuando el lanzador resuelve el perfil. Una ruta con resolución nativa
delega en el motor. Indica un perfil explícito para comparar ejecuciones con la misma política.

| Modelo | Ajuste TOML | Perfil omitido en el punto de entrada |
| --- | --- | --- |
| Qwen4-35B-A3B | EXACT | `strix run` y `strix-serve` en HIP seleccionan EXACT. La CLI HIP nativa selecciona EXACT para el objetivo reconocido y recurre a FAST si no se identifica el archivo. |
| Qwen3.8-Flash-Next | FAST | La CLI HIP nativa y `strix run` / `strix-serve` en HIP resuelven FAST. |
| Inkling 2 Mini, ERNIE 5.5 Flash Preview | FAST | FAST en las rutas admitidas del lanzador. ERNIE HIP delega en el resolver nativo. |
| DeepSeek V4.1 Flash, MiniMax M3.1 Flash, GLM-5.3 Flash, Qwen3.8-27B, Hy4-flash | FAST | FAST cuando se resuelve mediante el ajuste del lanzador. |
| Nemotron 3.5 Bolt E4B | FAST | Ajuste del lanzador FAST. Las herramientas nativas Gemma 4 resuelven EXACT al omitir el perfil o con `--profile default`. |

### Inspeccionar la configuración efectiva

Añade `--print-effective-config` (o su alias `--print-config`) al comando de arranque. En `strix run` y `strix-serve`
ponlo antes de `--` y conserva los archivos y argumentos de la familia. Comprueba el perfil resuelto,
los pesos, la política de KV y el borrador. Tras el arranque, consulta el servicio en `/v1/capabilities`.
Consulta la [referencia de CLI](docs/getting-started/strix-cli.md), los [controles](docs/toggles.es.md) y la
[guía de calidad y profundidad adaptativa](docs/quality/adaptive-depth.md).

<a id="results"></a>

## Resultados

Para la tabla más reciente de resultados verificados (`2026-12-23`, `main` @ `cd80fd8fcd`), consulta
[README.md](README.md#results) y el [registro de récords](docs/records/best_on_record.md).

Selección de resultados medidos en Strix Halo (HIP, potencia de fábrica, pares por USB4) de la campaña del 2026-12-11
y en NVIDIA RTX PRO 6000 (CUDA, límite de 522 W) de la campaña del 2026-11-30. El rendimiento depende de la carga.
C1 es un cliente y C8 son ocho clientes concurrentes.

### Strix Halo (HIP) — Una petición

| Modelo | Hardware | Perfil / carga | Decode (tok/s) | Prefill 32K (tok/s) |
| --- | --- | --- | ---: | ---: |
| Qwen4-35B-A3B | 1 nodo | FAST nativo MTP, Q4_K (código / JSON / prosa); prefill FAST / TURBO | 154.2 / 160.9 / 72.6 | 2,539 / 3,324 |
| Qwen4-35B-A3B | Par USB4 | TURBO, prefill cooperativo (32K) | — | 5,150 |
| DeepSeek V4.1 Flash | Par USB4 | FAST (C1 edición / prosa; expertos A8 32.5K; W4A4 opcional estable 2,038.7–2,053.5) | 77.7 / 36.9 | 1,881–1,887 |
| GLM-5.3 Flash | Par USB4 | FAST EXL3 (C1 prosa; prefill 32.5K; `fast_i4` 952.5) | 36.2 | 935.9 |
| MiniMax M3.1 Flash | Par USB4 | FAST HTTP (C1 edición / prosa; sin borrador 19.73; prefill 32.5K) | 26.2 / 20.1 | 680.5 |
| Hy4-flash | Par USB4 / 1 nodo | FAST HTTP TP2 MTP (31.26) / 1 nodo (23.2, prefill 32.5K), ref BASE | 31.26 / 23.2 | 688.7 |
| ERNIE 5.5 Flash Preview | Par USB4 | Reparto por capas, DSpark `--draft auto` (código / prosa) | 22.40 / 21.05 | 120.1 *(exacto)* |
| Nemotron 3.5 Bolt E4B | 1 nodo | FAST (2K MTP / 8K; prefill 32.5K) | 205.6 / 73.9 | 4,345.1 |
| Inkling 2 Mini | 1 nodo | FAST (decode C1; prefill 35K) | 51.7 | 1,889.2 |

### Strix Halo (HIP) — Servicio HTTP concurrente (C8)

| Modelo | Hardware | Perfil / carga | Clientes | Agregado (tok/s) |
| --- | --- | --- | ---: | ---: |
| Qwen4-35B-A3B | 1 nodo | Q4_K_A8, código / JSON / prosa | 8 | 237.2 / 238.5 / 189.1 |
| DeepSeek V4.1 Flash | Par USB4 | FAST, edición / prosa | 8 | 139.8 / 146.1 |
| MiniMax M3.1 Flash | Par USB4 | FAST, prosa (por defecto / sin borrador) | 8 | 98.8 / 48.48 |
| GLM-5.3 Flash | Par USB4 | FAST, prosa de extremo a extremo | 8 | 72.9 |
| Hy4-flash | 1 nodo | FAST, extremo a extremo, referencia BASE | 8 | 46.6 |
| Nemotron 3.5 Bolt E4B | 1 nodo | FAST, `--streams 8` | 8 | 250.1 |
| Inkling 2 Mini | 1 nodo | FAST / TURBO | 8 | 240.1 / 316.5 |

### NVIDIA RTX PRO 6000 (CUDA, 522 W)

Medido en la [campaña del 2026-11-30](docs/results.es.md#rtx-pro-6000-cuda) (`697e0a9296` / `4598ff4edc`), FAST con
borrador por defecto, decode greedy C1 (256 tokens, sin incluir TTFT).

| Modelo | Ruta | Borrador | Contenido / prompt | Decode (tok/s) |
| --- | --- | --- | --- | ---: |
| Qwen3.8-Flash-Next | HTTP C1 (GSQ-RCO-IQ3_S) | MTP | Código / Prosa / Chat (~2K–25K) | 127.9–134.1 / 142.9–155.1 / 121.4–138.9 |
| Qwen3.8-27B | CLI C1 | MTP | Código / Prosa / Razonamiento (129 tok) | 269.3–276.0 / 159.4–160.9 / 238.1–241.5 |
| Inkling 2 Mini | HTTP C1 | Auto | Código / Prosa / Chat (~2K–28K) | 61.0–88.7 / 60.1–96.4 / 58.9–90.7 |

[Campañas completas y tablas históricas](docs/results.es.md) · [Metodología](docs/methodology.es.md) ·
[Registro de récords](docs/records/best_on_record.md)

<details>
<summary>Comparación histórica de perfiles que comprueba la CI</summary>

Consulta la [campaña del 2026-11-25](docs/results.es.md#evaluación-de-perfiles-en-strix-halo-2026-11-25) para ver las condiciones de medición.

| Modelo | Hardware | Ruta | Modo de decode | Perfil | Prompt (tokens) | Decode (tok/s) | Prefill (tok/s) | Main |
|---|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | par | HTTP servido | DSpark (por defecto) | EXACT | 1,971 / 7,994 / 30,975; decode tras 344 | 57.2 / 57.7 | 2K 782 / 739, 8K 1,101 / 1,111, 32K 1,273 / 1,245 | `ca2de6ae8` |
| DeepSeek V4.1 Flash | par | HTTP servido | DSpark (por defecto) | FAST | igual | 53.4 / 53.7 | 2K 969 / 922, 8K 1,425 / 1,588, 32K 1,689 / 1,708 | `ca2de6ae8` |
| DeepSeek V4.1 Flash | par | HTTP servido | DSpark (por defecto) | TURBO (= palancas FAST) | igual | — | 8K 1,444 / 1,591, 32K 1,683 / 1,710 | `ca2de6ae8` |
| MiniMax M3.1 Flash | par | HTTP servido | plain | EXACT | 1,102 / 7,791 / 30,179; decode tras 508 | 27.0 / 26.9 (tras 1,102: 32.6 / 28.7) | 1K 417 / 451, 8K 667 / 587, 32K 590 / 565 | `ca2de6ae8` |
| MiniMax M3.1 Flash | par | HTTP servido | plain | FAST | igual | 27.1 / 26.9 | 1K 415 / 457, 8K 709 / 660, 32K 640 / 611 | `ca2de6ae8` |
| MiniMax M3.1 Flash | par | HTTP servido | plain | TURBO | igual | 26.7 / 26.6 | 1K 422 / 459, 8K 709 / 662, 32K 674 / 624 | `ca2de6ae8` |
| GLM-5.3 Flash | par | HTTP servido | por defecto | EXACT | 2,037 / 8,108 / 31,258; decode tras 362 | 40.2 / 42.8 | 2K 531, 8K 629 / 604, 32K 578 / 552 | `ca2de6ae8` |
| GLM-5.3 Flash | par | HTTP servido | por defecto | FAST (prefill exacto en esta ejecución) | igual | 41.1 / 41.1 | 2K 530, 8K 628 / 596, 32K 568 / 545 | `ca2de6ae8` |
| GLM-5.3 Flash | par | HTTP servido | por defecto | TURBO (prefill WMMA FP16) | igual | 41.3 / 41.3 | 2K 718, 8K 949 / 941, 32K 879 / 854 | `ca2de6ae8` |
| Qwen3.8-Flash-Next | 1 nodo | CLI | plain (sin bundle del drafter MTP en nuestros nodos) | EXACT | 2,048 / 8,192 / 32,500 | 20.6–22.1 | 2K 1,435, 8K 1,667 / 1,840, 32K 1,669 / 1,677 | `ca2de6ae8` |
| Qwen3.8-Flash-Next | 1 nodo | CLI | plain | FAST | igual | 21.6–21.9 | 2K 1,673, 8K 1,865 / 1,880, 32K 1,681 / 1,663 | `ca2de6ae8` |
| Qwen3.8-Flash-Next | 1 nodo | CLI | plain | TURBO (= palancas FAST) | igual | 21.5–21.8 | 2K 1,188 (una ejecución), 8K 1,915, 32K 1,665 | `ca2de6ae8` |
| Qwen3.8-27B | 1 nodo | CLI | MTP (por defecto) | EXACT | 2,048 / 8,192 | 2K 35.2 / 35.3, 8K 25.8 / 25.0 | 2K 187–199, 8K 115–117 | `ca2de6ae8` |
| Qwen3.8-27B | 1 nodo | CLI | plain (`--no-mtp`) | EXACT | 2,048 / 8,192 | 2K 14.05, 8K 13.22 | 2K 195, 8K 121 | `ca2de6ae8` |
| Qwen3.8-27B | 1 nodo | CLI | MTP (por defecto) | FAST (TURBO = FAST) | 2,048 / 8,192 | 2K 35.2, 8K 25.0–25.1 | 2K 188–196, 8K 115–117 | `ca2de6ae8` |
| Qwen3.8-27B | par (TP) | CLI | MTP (por defecto) | EXACT / FAST | 2,048 | 45.4 / 45.5 | — | `ca2de6ae8` |
| Qwen3.8-27B | par (TP) | CLI | plain | EXACT | 2,048 | 20.22 | — | `ca2de6ae8` |
| Hy4-flash | par (reparto por capas) | CLI | plain | FAST (el par siempre usa prompt por lotes) | 4,096 / 8,192 / 32,500 | 12.3–14.0 | 4K 1,265 / 1,216, 8K 1,327 / 1,387, 32K 1,328 (una ejecución) | `ca2de6ae8` |
| Hy4-flash | par (TP) | CLI | plain | FAST / `exact` | 1,024 | 22.64 / 22.42 | — | `ca2de6ae8` |
| Inkling 2 Mini | 1 nodo | HTTP servido | plain | EXACT | 2,280 / 9,116 / 35,170; decode tras 396 | 23.6 / 23.6 (tras 35,170: 20.9) | 2K 591 / 591, 8K 601 / 595, 32K 578 / 568 | `ca2de6ae8` |

</details>

## Funciones avanzadas

- **Dashboard Web embebido y telemetría.** Todos los servidores HTTP y `strix-router` sirven un panel autocontenido
  en `GET /` y `GET /dashboard`, respaldado por `GET /api/status` (alias `GET /status`) y `GET /router/status`, con
  histogramas ligeros de TTFT/decode siempre activos y bloques canónicos opcionales de memoria, especulación y transporte.
- **Dos nodos por USB4.** Usa réplicas para atender más peticiones o una partición admitida para
  repartir el modelo y cooperar en el prefill. [Modos de dos nodos](docs/engine/serve/two-node.md) · [Configurar USB4](docs/pair-setup.es.md)
- **Decodificación especulativa.** El modelo objetivo verifica las propuestas de MTP, DSpark, DFlash2
  o la búsqueda de tokens cuando la ruta los admite. [Ajustes y controles del borrador](docs/engine/speculative/decode-defaults.md)
- **Formatos de pesos.** GGUF, trellis (EXL3) y los paquetes rot-lut ligados a un checkpoint tienen
  lectores y rutas de ejecución específicos. [Formatos de pesos](docs/engine/weight-formats.md) · [Paquetes rot-lut](docs/formats/rot-lut.es.md)
- **Entrada de imágenes.** DeepSeek HTTP en par admite imágenes con la torre correspondiente. Qwen4, GLM e
  Inkling ofrecen adaptadores con evidencia y límites propios de cada ruta. [Guía de visión](docs/engine/vision.es.md)

## Arquitectura y contribución

Las especificaciones TOML enlazan los roles de los tensores y la aritmética de cada modelo con los kernels,
la carga, el estado, la planificación, la especulación y el transporte compartidos. Al integrar un modelo,
asigna cada etapa a su componente compartido e incluye la evidencia de cualificación exigida.

[Arquitectura](docs/architecture/README.md) · [Núcleos compartidos](docs/engine/shared-cores.es.md) ·
[Añadir un modelo](docs/engine/adding-a-model.es.md) · [Reglas de contribución](AGENTS.md)

## Documentación

**[Índice de documentación](docs/README.md)**

- [Primeros pasos](docs/getting-started/README.es.md) · [Referencia de CLI](docs/getting-started/strix-cli.md) · [Matriz de soporte](docs/support-matrix.md) · [Paquetes precompilados](docs/releasing/prebuilt-packages.md)
- [Servicio HTTP](docs/serving.es.md) · [Estado del servicio](docs/operations/service-health.md) · [Comprobaciones de arranque](docs/operations/startup-preflight.md)
- [Especificaciones de modelo](docs/model-specification.es.md) · [Reproducir mediciones](docs/reproduce.md) · [Catálogo de optimizaciones](docs/optimizations.md)

<a id="related-repositories"></a>

## Repositorios relacionados, procedencia y licencia

[Controlador USB4](https://github.com/hyukudan/strix-halo-usb4-driver) ·
[Strix Trellis](https://github.com/hyukudan/strix-trellis) ·
[Router TensorMeld](https://github.com/hyukudan/tensormeld) ·
[Transferencia de expertos Tierstream](https://github.com/hyukudan/tierstream)

<a id="license"></a>

El motor usa la [licencia Apache 2.0](LICENSE). El [módulo del kernel Linux](lab/direct_gpu_stream/kernel/)
usa GPL-2.0-only. El código incorporado conserva sus licencias y avisos. Los pesos tienen condiciones propias,
incluidas las condiciones no comerciales por defecto de MiniMax M3.1-Flash. Consulta la
[procedencia de los modelos](docs/reproduce.md#models-and-provenance) y el [registro de fuentes](docs/reference/sources-ledger.md).
