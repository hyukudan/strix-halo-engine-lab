# Strix Halo engine lab

[English](README.md) · [Español](README.es.md)

Strix es un motor de inferencia nativo para AMD Strix Halo (`gfx1151`, ROCm/HIP), en un nodo o en dos nodos
unidos por USB4. También tiene rutas CUDA para NVIDIA RTX y un backend Metal en fase de referencia (solo
compila, sin ningún modelo enlazado; consulta la [matriz de soporte](docs/support-matrix.md)). Todos los modelos
se ejecutan sobre un núcleo compartido: los mismos kernels, cargadores, estado KV, especulación, servidor y
transporte, con el modelo escrito como una especificación.

El valor por defecto es la ruta rápida. Una opción que supera su validación y muestra una ganancia medida queda
activada por defecto en el régimen donde se midió, así que un comando normal no necesita variables de entorno.
Los interruptores sirven para apagar cosas.

- **Modelos.** Qwen4-35B-A3B, DeepSeek V4.1 Flash, MiniMax M3.1 Flash, GLM-5.3 Flash, ERNIE 5.5 Flash Preview,
  Inkling 2 Mini, Nemotron 3.5 Bolt E4B (motor Gemma 4) y Hy4-flash, cada uno con CLI y con un servidor HTTP
  compatible con OpenAI. También están enlazados Qwen3.8-Flash-Next, Qwen3.8-27B, MiniMax H3 (audio + vídeo) y
  MiniMax-H3-Image (texto a imagen). [Catálogo de modelos](#models).
- **Especificaciones.** Los modelos declaran el pase hacia adelante, los tensores, el estado y los borradores
  sobre el núcleo compartido. Cada ruta de generación enlaza por defecto el borrador de su modelo; los ficheros
  compatibles y la verificación del modelo objetivo deciden si una petición puede usarlo.
  [Especificaciones de modelo](docs/model-specification.es.md) ·
  [Servicio en cohorte](docs/engine/scheduling/multi-request-cohort.md#shared-serving-decoder) ·
  [Estado KV](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).
- **Asignación.** La asignación usa la memoria y el ancho de banda declarados o medidos. El catálogo de
  dispositivos incluye un perfil Gorgon Halo de 192 GiB con presupuestos por rango ajustables; su calibración de
  ancho de banda está pendiente. [Topología y reparto por rango](docs/engine/topology.es.md) ·
  [Inferencia en dos nodos](docs/engine/serve/two-node.md).
- **Perfiles.** EXACT conserva los bits de la referencia declarada. FAST es el perfil predeterminado en
  producción y activa las mejoras que superan la validación v2. `--profile turbo` añade las mejoras TURBO
  cualificadas. [Perfiles y validación v2](docs/methodology.es.md#perfiles-y-validación-v2) ·
  [Baja precisión](docs/architecture/06-quantization-and-numerics.md#shared-low-precision-operations).

## Valores por defecto y cómo apagarlos

Cada perfil activa sus palancas automáticamente cuando se cumplen sus condiciones de ejecución. No hay que
encender nada.

| Para obtener | Use |
| --- | --- |
| La referencia bit a bit del motor | `--profile exact` |
| Todas las opciones apagadas | `--baseline` o la variable de línea base del motor (`STRIX_BASELINE=1` en Qwen) |
| Una sola palanca apagada | Su propio interruptor a `0`, por ejemplo `STRIX_HC_C1_INJECT_NORM=0` ([toggles](docs/toggles.es.md), [inventario de palancas](docs/levers/README.md)) |
| Decodificación sin borrador | `--no-mtp` o `STRIX_MTP=0` (los mismos tokens, uno a uno) |
| La asignación anterior del router | `strix-router --preset incumbent`, o una sola regla apagada con `--no-work-aware`, `--no-idle-peer-guard`, `--no-slot-cap` |
| El corte o el transporte anteriores del prefill en par | `STRIX_QWEN_PF_PIPE_CUT=19`, `--transport usb4gpu` o `--transport tcp` |
| Lo que ejecutará un comando, sin ejecutarlo | `--print-effective-config` |

Tres cosas siguen siendo opcionales porque sus validaciones no se han ejecutado. Se enumeran para que nadie
suponga lo contrario.

- Los packs rot-lut cambian bits. Un pack de 6 bits pide la validación FAST y un pack con alguna entrada de
  4 bits pide la validación TURBO, así que `rot_lut4+6` se enlaza con `--profile turbo`. EXACT nunca enlaza un
  pack.
- La decodificación con grafo capturado es `--execution-mode graph`. El valor por defecto es `eager`.
- Las [opciones de profundidad adaptativa y SCL](docs/quality/adaptive-depth.md) están apagadas por defecto y
  conservan la profundidad nativa de cada modelo, incluido el bucle entrenado de Inkling 2 Mini.
  [Q-gate](docs/quality/q-gate.md) las evalúa.

## Inicio rápido

### Compilación

Un nodo. Necesita el toolchain de ROCm, el GGUF del modelo y un fichero `prompt.ids` generado con el
tokenizador.

```bash
git clone https://github.com/hyukudan/strix-halo-engine-lab.git
cd strix-halo-engine-lab
export PATH=/opt/rocm/core-10.1/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/bin/amdclang++ \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON \
  -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON \
  -DSTRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON \
  -DSTRIX_USE_OPENSSL_SHA256=ON -DBUILD_TESTING=ON
ninja -C build strix-hip-decode-token strix strix-serve strix-router strix-rot-lut-pack-build
```

### Qwen4-35B-A3B en un nodo

Construya el GGUF y su fichero MTP a partir de la publicación BF16 con el
[conversor de Qwen4](tools/qwen4/convert.py) (`--mtp-out FILE`). La
[guía de packs](docs/models/qwen4-35b-a3b.md) enumera los packs.

```bash
# CLI: sin variables de entorno
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256

# Servidor compatible con OpenAI
./build/strix-serve --model qwen4-35b-a3b --asset qwen4-35b-a3b-q4_k.gguf --port 8080
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}'
```

- La ejecución imprime un recibo JSON con los IDs de token y los tiempos. `--print-effective-config` imprime
  la configuración resuelta antes de cualquier trabajo en el dispositivo.
- Con el [fichero MTP](docs/engine/speculative/mtp-native-cli.md#default-mtp-drafter-bundle) junto al modelo,
  el comando decodifica con especulación MTP exacta. Sin él, genera los mismos tokens uno a uno.
- La compilación HIP admite `qwen4-35b-a3b` directamente y el servidor informa de ese identificador de modelo.
  La compilación CUDA todavía necesita `STRIX_QWEN_DESCRIBED_MODELS=qwen4-35b-a3b`.
- `GET /v1/capabilities` describe lo que ejecuta el servidor. Un campo de generación que el servidor no
  ejecuta se rechaza con un 400 que lo nombra. [Servidor](docs/engine/serving/serving.md).

### Borrador por bloques DFlash2

`--dflash DIR` carga el borrador por bloques declarado en la especificación del modelo. El modelo objetivo
sigue verificando cada token, así que los tokens emitidos son los del mismo comando sin el borrador.

```bash
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256 --dflash DFLASH_DIR
```

Un pack rot-lut del borrador situado junto a él se encuentra y se enlaza al arrancar. `--dflash-rot-lut PACK`
indica uno concreto y `--dflash-rot-lut off` no enlaza ninguno. La cabeza reducida está activada en FAST y
TURBO (`STRIX_DFLASH_SHORTLIST_HEAD=0` restaura la cabeza completa).
[Palancas del borrador por bloques](docs/engine/speculative/block-drafter-levers.md).

### Packs rot-lut en un solo comando

[rot-lut](docs/formats/rot-lut.es.md) es el formato de pesos propio del motor, de 4 y 6 bits, para `gfx1151`.
Un solo comando codifica un checkpoint: expertos enrutados a 4 bits, capas densas y cabeza a 6 bits.

```bash
./build/strix-rot-lut-pack-build --weights MODEL.gguf --auto 4+6 --family qwen \
  --dflash DRAFTER.safetensors            # escribe MODEL.rotlut-pack y el pack del borrador junto a sus ficheros
./build/strix-hip-decode-token MODEL.gguf $(cat prompt.ids) --generate 256 --profile turbo \
  --rot-lut-pack MODEL.rotlut-pack
```

- El pack queda ligado al resumen del checkpoint del que se codificó. Un pack obsoleto se omite con un
  registro que lo nombra y nunca impide un arranque.
- `STRIX_ROT_LUT_PACK=auto` busca el pack vecino (primero `<stem>.rotlut-pack`) en FAST y TURBO para las
  familias que usan el enlace compartido (ERNIE, Hy4-flash, Inkling 2 Mini). Qwen recibe `--rot-lut-pack`.
- La calidad del modelo con la validación v2 está pendiente para todos los packs, así que ninguno es todavía
  un valor por defecto. [Enlace de packs](docs/engine/rot-lut-pack-binding.md) ·
  [construcción en un solo comando](docs/formats/rot-lut.es.md#construcción-en-un-solo-comando---auto).

### Packs aceleradores precompilados (Hugging Face)

Tres repositorios públicos en [hyukudan](https://huggingface.co/hyukudan) contienen ficheros de borrador y
rot-lut ya preparados. Cada uno incluye `SHA256SUMS.txt`, una licencia Apache-2.0 y una ficha con la procedencia
y los límites.

| Repositorio | Ficheros | Estado actual |
| --- | --- | --- |
| [Qwen4-35B-A3B-MTP-Q8_0](https://huggingface.co/hyukudan/Qwen4-35B-A3B-MTP-Q8_0) | `qwen4-35b-a3b-mtp-1207-q8_0.gguf` (883 MiB) y su recibo de reorganización | Se encuentra automáticamente en `MTP/` junto al GGUF de Qwen4. El modelo objetivo verifica los borradores. |
| [Qwen4-35B-A3B-strix-rot-lut46](https://huggingface.co/hyukudan/Qwen4-35B-A3B-strix-rot-lut46) | `qwen4-bound-lut46.rotlut-pack` (16,2 GiB, pack `rot_lut4+6` del modelo objetivo) y `qwen4-dflash2-lut4-36.rotlut-pack` (127 MiB, pack `rot_lut4` del borrador DFlash2) | Opcional, solo TURBO. El pack del modelo objetivo cambia bits y no tiene veredicto de la validación v2. |
| [Inkling-2-Mini-strix-rot-lut46](https://huggingface.co/hyukudan/Inkling-2-Mini-strix-rot-lut46) | Packs `inkling2-dflash2-lut4` (193 MiB), `inkling2-mini-dense-head-lut46` (721 MiB) e `inkling2-mini-mtp-lut4` (157 MiB) | Artefactos de formato. Sin ejecución en dispositivo con Inkling 2 Mini y sin veredicto de la validación v2. |

**Descarga y verificación.** `hf` se instala con `pip install -U huggingface_hub`. Las versiones anteriores lo
llaman `huggingface-cli download`, con los mismos argumentos.

```bash
hf download hyukudan/Qwen4-35B-A3B-MTP-Q8_0 --local-dir MTP                 # junto al GGUF de Qwen4
hf download hyukudan/Qwen4-35B-A3B-strix-rot-lut46 --local-dir packs/qwen4
hf download hyukudan/Inkling-2-Mini-strix-rot-lut46 --local-dir packs/inkling2
for d in MTP packs/qwen4 packs/inkling2; do (cd "$d" && sha256sum -c SHA256SUMS.txt); done
```

**Borrador MTP de Qwen4.** Con `MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf` junto al modelo objetivo, los comandos
normales decodifican con especulación MTP exacta. `--no-mtp` genera los mismos tokens uno a uno.

```bash
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256
./build/strix-serve --model qwen4-35b-a3b --asset qwen4-35b-a3b-q4_k.gguf --port 8080
```

**Packs rot-lut de Qwen4.** Necesitan una compilación que incluya el enlace de packs rot-lut (`--rot-lut-pack`,
`--dflash-rot-lut`). El pack del modelo objetivo nunca se busca automáticamente, así que hay que indicarlo.

```bash
# CLI: pack rot_lut4+6 del modelo objetivo
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256 --profile turbo \
  --rot-lut-pack packs/qwen4/qwen4-bound-lut46.rotlut-pack --rot-lut-source qwen4-35b-a3b-bf16-pleiq4nl.gguf

# CLI: lo mismo, más el borrador DFlash2 con su pack rot_lut4
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256 --profile turbo \
  --rot-lut-pack packs/qwen4/qwen4-bound-lut46.rotlut-pack --rot-lut-source qwen4-35b-a3b-bf16-pleiq4nl.gguf \
  --dflash DFLASH_DIR --dflash-rot-lut packs/qwen4/qwen4-dflash2-lut4-36.rotlut-pack

# HTTP: los mismos interruptores como variables de entorno del servidor
STRIX_ROT_LUT_PACK=packs/qwen4/qwen4-bound-lut46.rotlut-pack \
STRIX_ROT_LUT_SOURCE=qwen4-35b-a3b-bf16-pleiq4nl.gguf \
  ./build/strix-serve --model qwen4-35b-a3b --profile turbo --asset qwen4-35b-a3b-q4_k.gguf --port 8080
```

- **Checkpoint de origen.** `qwen4-bound-lut46` se codificó a partir del GGUF BF16 que escribe el
  [conversor de Qwen4](tools/qwen4/convert.py) (`qwen4-35b-a3b-bf16-pleiq4nl.gguf`, SHA-256
  `d8fe6faf47b55cfc6753675c23b1bd39d46b67dd95459b180b4b2d8a13a54965`). Se sirve sobre el GGUF Q4_K mediante
  `--rot-lut-source`. Ninguno de los dos GGUF está publicado, así que construya ambos y compare antes el
  resumen del BF16.
- **Otro GGUF base.** Un pack nunca se enlaza a otros bytes; el motor nombra la discrepancia. Codifique el
  suyo: `./build/strix-rot-lut-pack-build --weights YOUR.gguf --auto 4+6 --family qwen`, y pase el
  `YOUR.rotlut-pack` resultante a `--rot-lut-pack`.
- **Pack del borrador.** `qwen4-dflash2-lut4-36` está ligado al `model.safetensors` de
  [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). El modelo objetivo
  verifica cada token propuesto, así que este pack no puede cambiar los IDs de salida.
- **Qué esperar.** El pack del modelo objetivo es una identidad numérica distinta de Q4_K. Los pesos
  almacenados siguen residentes junto a él, así que añade memoria. Aquí no se afirma ninguna velocidad: lo
  decidirá la campaña en `main` fusionado.
- **Inkling 2 Mini.** Solo `inkling2-dflash2-lut4` tiene una ruta que lo lee (`--dflash-rot-lut`), y esa ruta
  todavía no está en `main`. `inkling2-mini-dense-head-lut46` es todo de 6 bits, no tiene entrada de cabeza y
  el enlace actual de Inkling lo rechaza, porque contiene tensores sin etapa declarada. Ninguna ruta lee
  todavía `inkling2-mini-mtp-lut4`. Cada pack se puede comprobar contra su checkpoint de origen:

```bash
./build/strix-rot-lut-pack-build --inspect packs/inkling2/inkling2-dflash2-lut4.rotlut-pack \
  --weights model.safetensors
```

### Dos nodos por USB4

**Réplicas detrás del router.** Cuando el modelo cabe en un nodo, ejecute un servidor por nodo y ponga
`strix-router` delante. El router arranca con el preset `optimal`: asignación por coste, la protección del
nodo inactivo, el límite de slots y el crédito de KV que publican los workers.

```bash
# en cada nodo
./build/strix-serve --model qwen4-35b-a3b --asset qwen4-35b-a3b-q4_k.gguf --bind 0.0.0.0 --port 8080
# en el nodo al que hablan los clientes
./build/strix-router --listen 0.0.0.0:8090 --replica http://NODE_A:8080 --replica http://NODE_B:8080
```

**Prefill en par.** Dos nodos cooperan en un prompt largo y la decodificación continúa en el rango 0. Ejecute
el mismo binario, modelo y prompt en ambos nodos, con `R` igual a `0` y a `1`.

```bash
STRIX_QWEN_PF_PIPE=1 STRIX_QWEN_PF_PIPE_DECODE=1 \
  ./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf $(cat prompt.ids) --generate 256 --rank "$R"
```

El modelo de 40 capas se corta en la capa 20 y las etapas se comunican por `usb4auto`. La ruta de host por
USB4 envía trozos de 4 MiB encadenados bajo un solo CRC, y los intercambios directos entre GPU se ponderan por
la tasa medida de cada cable.
[Prefill en par](docs/engine/prefill/pair-prefill.md) · [router](docs/router.es.md) ·
[transporte](docs/engine/transport/communicator.md) · [configuración del par](docs/pair-setup.es.md).

**Modelos que requieren el par (DeepSeek).** Dos nodos de 128 GB y dos cables USB4. Ejecute en ambos nodos, con
`--rank 1` y la otra dirección en el segundo:

```bash
scripts/pair/ds41-pair init --rank 0 --peer user@node-b --model-dir /path/to/models
scripts/pair/ds41-pair check && scripts/pair/ds41-pair driver && scripts/pair/ds41-pair build && scripts/pair/ds41-pair fetch
scripts/pair/ds41-pair run --both    # solo rank 0
scripts/pair/ds41-pair smoke         # solo rank 0
```

El script imprime los pasos de root y nunca los ejecuta en silencio. Detalles:
[configuración del par](docs/pair-setup.es.md).

### Todos los modelos

`strix-serve --model NAME` arranca el servidor configurado y `strix run --model NAME` genera desde la CLI.
FAST es el perfil por defecto, así que `--profile fast` es opcional en los comandos siguientes. Para los
comandos cortos, ponga el fichero local y los argumentos de lanzamiento en `launch/NAME.toml` en su directorio
de trabajo, un fichero por modelo en cada nodo. Las rutas del fichero son relativas al directorio de trabajo.

```toml
# launch/qwen4-35b-a3b.toml
[serve]
asset = "MODEL.gguf"

[run]
asset = "MODEL.gguf"
args = ["--prompt-ids", "prompt.ids", "--generate", "256"]
```

Un `backend = "hip"` o `backend = "cuda"` opcional selecciona el backend. Para un par, ponga las opciones de
rango y transporte en `args` en cada nodo. `--print-effective-config` antes de `--` imprime la columna de
palancas seleccionada, los formatos de pesos, la política de KV y la declaración del borrador, y termina.

| Modelo | Dispositivo | Servidor | CLI |
|---|---|---|---|
| Qwen3.8 Flash Next | Strix, un nodo | `strix-serve --model qwen3.8-flash-next --profile fast --asset MODEL.gguf -- --prompt-ids calibration.ids --generate 64` ([prompt de calibración](docs/models/qwen3.8/README.md#serving-quick-start)) | `strix run qwen3.8-flash-next --profile fast --asset MODEL.gguf -- --prompt-ids prompt.ids --generate 256` |
| Qwen3.8 Flash Next | Par Strix | CLI del par | `strix run qwen3.8-flash-next --profile fast --asset MODEL.gguf -- --prompt-ids prompt.ids --generate 256 --deploy deploy.toml --rank R --transport usb4auto` |
| Qwen3.8 Flash Next | RTX, Windows | `strix-serve --model qwen3.8-flash-next --profile fast --backend cuda --asset MODEL.gguf -- --tables TABLES --rope-table rope_cs.bin` | — |
| Qwen3.8-27B | Strix, un nodo | — | `strix run qwen3.8-27b --profile fast --asset MODEL.gguf -- --prompt-ids @prompt.ids --gen 256` |
| Qwen3.8-27B | Par Strix | — | `strix run qwen3.8-27b --profile fast --asset MODEL.gguf -- --prompt-ids @prompt.ids --gen 256 --tp-rank R --tp-transport usb4auto` |
| Qwen3.8-27B | RTX, Windows | — | `strix run qwen3.8-27b --profile fast --backend cuda --asset MODEL.gguf -- --prompt-ids IDS --n-gen 256` |
| DeepSeek V4.1 Flash | Par Strix | `strix-serve --model deepseek-v4.1-flash --profile fast --asset MODEL.gguf -- --rank R --transport usb4auto` | `strix run deepseek-v4.1-flash --profile fast --asset MODEL.gguf -- --rank R --transport usb4auto` |
| DeepSeek V4.1 Flash | RTX, Windows | Worker con estado importado | `strix run deepseek-v4.1-flash --profile fast --backend cuda --asset MODEL.gguf -- --receipt RECEIPT.json --import-state STATE.bin --ref GREEDY.log` |
| MiniMax M3.1 Flash | Par Strix | `strix-serve --model minimax-m3.1-flash --profile fast --asset MODEL_DIR -- --rank R --transport usb4-auto` | `strix run minimax-m3.1-flash --profile fast --asset MODEL_DIR -- R usb4-auto OUTPUT_DIR` |
| GLM-5.3 Flash | Par Strix | `strix-serve --model glm-5.3-flash --profile fast --asset MODEL_DIR -- --world 2 --rank R --transport usb4-auto` | `strix run glm-5.3-flash --profile fast --asset MODEL_DIR -- --world 2 --rank R --transport usb4-auto --prompt PROMPT.u32 --decode 64` |
| Nemotron 3.5 Bolt E4B | Strix, un nodo | `strix-serve --model nemotron-3.5-bolt-e4b --profile fast --asset MODEL.gguf -- --rope-tables TABLES --tokenizer tokenizer.json` | `strix run nemotron-3.5-bolt-e4b --profile fast --asset MODEL.gguf -- --rope-tables TABLES --ids prompt.ids --max-tokens 256` |
| Hy4 Flash | Strix, un nodo | Inspección en el host | `strix run hy4-flash --profile fast --asset PART1.gguf -- PART2.gguf --ids-file prompt.ids --gen 256` |
| Hy4 Flash | Par Strix | Inspección en el host | `strix run hy4-flash --profile fast --asset PART1.gguf -- PART2.gguf --ids-file prompt.ids --gen 256 --rank R --transport usb4auto` |

Ejecute los comandos de par en ambos nodos y sustituya `R` por `0` y `1`. El comando de par de Qwen Flash Next
usa un fichero de despliegue que declara una canalización. Los guiones indican rutas de lanzador no
disponibles. Los recibos de la CLI de Hy4 usan BASE como referencia del dispositivo. Los objetivos de
compilación y los ficheros auxiliares necesarios están en las guías de cada motor.
[Primeros pasos](docs/getting-started/README.es.md)

La precisión de KV sigue al perfil. Las CLI de decodificación HIP de Qwen3.8-27B seleccionan KV Int8G16 en
FAST. HIP TURBO selecciona Int4G16 y se puede cambiar con `--kv int8` o `--kv bf16`. Qwen denso en CUDA
selecciona KV E4M3 en los regímenes TURBO admitidos. DeepSeek conserva el KV definido por su modelo en todos
los perfiles.
[Valores por defecto y cualificación de KV](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).

## Qué añadió Wave 5E al núcleo compartido

Cada elemento vive en el código compartido, así que lo recibe todo modelo que enlaza la familia.

| Área | Qué es | Estado |
| --- | --- | --- |
| rot-lut4 / rot-lut6 | Filas rotadas, una tabla de niveles por matriz y escalas de cuarto de octava, a 4 o 6 bits por peso. Los kernels MoE enrutados fusionados usan 67–71 y 53–58 registros vectoriales y alcanzan la ocupación completa del dispositivo, 16 ondas, sin scratch ni spills. La caché de páginas del pack se libera tras la carga. | Los kernels coinciden bit a bit con la referencia del host. El enlace es opcional; validación v2 pendiente. [Formato](docs/formats/rot-lut.es.md) |
| DFlash2 | Borrador por bloques sobre las filas tomadas del modelo objetivo, con un pack rot-lut4 del borrador, una cabeza reducida sobre 98.304 ids estáticos más los ids de control, y un planificador que elige el ancho de verificación según el tiempo de ronda y la aceptación observados. | La verificación del objetivo es exacta. El recorte del planificador es opcional (`STRIX_MTP_BURST_DEPTH=1`). [Contrato](docs/engine/speculative/burst-depth-and-block-drafter-contract.md) |
| MTP y DSpark | Autoespeculación exacta desde un fichero auxiliar, enlazada por defecto en toda ruta de generación que tenga los ficheros. | Por defecto. [Decodificación especulativa](docs/architecture/09-speculative-decoding.md) |
| Transporte USB4 | Trozos de host de 4 MiB encadenados bajo un solo CRC, el cable más rápido primero, intercambios directos entre GPU ponderados por la tasa del cable y emparejamiento automático. | Por defecto, cada uno con su interruptor de apagado. [Comunicador](docs/engine/transport/communicator.md) |
| `strix-router` | Un motor por nodo detrás de una sola dirección. El preset `optimal` asigna según el trabajo valorado y el crédito de KV publicado. Las imágenes en línea entran en la clave de enrutado como un resumen. | Preset por defecto. [Router](docs/router.es.md) |
| Torre de visión | Un solo `vision::Encoder` para todas las familias; un modelo solo aporta un adaptador. El preprocesado del host usa varios hilos y los búferes del dispositivo salen de una reserva compartida. | En servicio en el par de DeepSeek. Los demás enlaces esperan su ejecución en el dispositivo. [Entrada de imágenes](docs/engine/vision.es.md) |
| Descubrimiento de packs vecinos | Una sola regla encuentra `<stem>.rotlut-pack` junto a un checkpoint, un directorio de checkpoint o un fichero de índice, y comprueba el resumen una vez. | A petición (`STRIX_ROT_LUT_PACK=auto`). [Enlaces de familia](docs/engine/family-multipliers.md) |

<a id="models"></a>

## Catálogo de modelos

Los ocho modelos principales, con lo que hace hoy cada ruta. "Enlazado" significa que la ruta de código existe
y supera sus tests de host; pasa a "cualificado" tras su ejecución en el dispositivo y su validación.

| Modelo | Topología | CLI | HTTP | Borrador | Entrada de imágenes | Enlace rot-lut |
| --- | --- | --- | --- | --- | --- | --- |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1 nodo, réplicas detrás del router o prefill en par | Sí | Sí | MTP por defecto; DFlash2 con `--dflash` | Enlazada (`--vision FILE`); ejecución en el dispositivo pendiente | Expertos enrutados, densas y cabeza |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4; RTX independiente | Sí | Sí | DSpark | En servicio en el par (`--vision`) | Cabeza (capa híbrida) |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4, TP2 | Sí | Sí, ocho contextos | DSpark | No | Sin enlazar |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4, TP2 | Sí | Sí, cohorte | MTP | Enlazada en la cohorte (`--vision`); torre en el host | Capa híbrida |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | Par USB4 | Sí | Sí | Automático cuando se admite | No | Cabeza |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo (HIP o CUDA) o réplicas | Sí | Sí | Automático (MTP, DFlash2) | Enlazada en CLI y HTTP con un solo adaptador; ejecución en el dispositivo pendiente | Cabeza y borrador DFlash2 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) (motor Gemma 4) | 1 nodo; prefill en par opcional | Sí | Sí | MTP | No | Cabeza y proyecciones densas |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | 1 nodo o par USB4 | Sí | Sí en un nodo; el par tensorial sirve un slot | Borrador | No | Cabeza |

Con las mismas entradas de petición, modelo, backend, perfil y valores de palanca, la CLI y el servidor
resuelven con el mismo código y deben producir la misma salida. Qwen3.8-27B y Hy4-flash pueden repartir el
prefill del par por capas y mantener la decodificación con paralelismo tensorial
([prefill en par](docs/engine/prefill/pair-prefill.md#layer-split-prefill-before-tensor-parallel-decode)).

### Pesos, memoria y perfiles

`fast` selecciona las opciones cualificadas para el régimen. `quality` usa un pack de mayor precisión donde
existe.

| Modelo | Uno / par | Perfiles | Memoria | Pesos |
|---|---|---|---|---|
| Qwen4-35B-A3B (GGUF Q4_K y otros packs) | uno, dos réplicas detrás del router o prefill en par | preset FAST del modelo, referencia EXACT, packs TURBO | cabe entero en un nodo de 128 GiB | se construye en local con el [conversor de Qwen4](tools/qwen4/convert.py); [guía de packs](docs/models/qwen4-35b-a3b.md) |
| Qwen3.8-Flash-Next (UD-Q4_K_XL) | uno, dos réplicas detrás de un router o prefill en par opcional | MTP con el paquete del borrador; prefill automático; `fast` | 111 GB de pesos en un nodo de 128 GB | [GGUF UD-Q4_K_XL](https://huggingface.co/hyukudan/Qwen3.8-Flash-Next-GGUF-mirror) (réplica de `unsloth`, leído tal cual se publica); [cabeza de borrador MTP Q8_0 destilada](https://huggingface.co/hyukudan/Qwen3.8-Flash-Next-MTP-distillG-Q8_0) |
| Qwen3.8-27B (IU4 GGUF) | uno o par TP, compilación HIP opcional | preset FAST del modelo, referencia EXACT, TURBO según la ruta | 128 GB por nodo | [contrato GGUF](docs/models/qwen3.8-27b/README.md) |
| Hy4-flash (Q4_K_M GGUF) | uno o par USB4, compilación HIP experimental | FAST por defecto; referencia BASE | 128 GB por nodo | [GGUF en dos partes](docs/models/hy4-flash/README.es.md#pack) |
| DeepSeek V4.1 Flash (expertos de 2 bits, denso trellis de 6.5 bits) | par por USB4 | preset FAST del modelo, referencia EXACT | 2 x 128 GB | [GGUF de expertos](https://huggingface.co/hyukudan/deepseek-v4.1-flash-gguf-mirror), [capa densa](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-dense-U6), [packs trellis](https://huggingface.co/hyukudan/DeepSeek-V4.1-Flash-1017-strix-trellis-EXL3) |
| MiniMax M3.1 Flash (EXL3 3.06 bpw) | par TP2 | preset FAST del modelo, referencia EXACT | 2 x 128 GB | [EXL3 3.06 bpw](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw-mirror) (réplica de `Mia-AiLab`, con nuestro draft EXL3); [origen del draft](https://huggingface.co/hyukudan/MiniMax-M3.1-Flash-DFlash2-mirror) |
| GLM-5.3 Flash (EXL3 4.05 bpw) | par TP2 | preset FAST del modelo, referencia EXACT, TURBO con prefill WMMA admitido | 2 x 128 GB | [EXL3 4.05 bpw](https://huggingface.co/hyukudan/GLM-5.3-Flash-exl3-mirror) (réplica de `turboderp`) |
| Inkling 2 Mini | uno con HIP o CUDA, o réplicas servidas | preset EXACT del modelo, FAST y TURBO según el régimen | Presupuesto al cargar | [Checkpoint y detalles de la ruta](docs/models/inkling2-mini/README.md) |
| ERNIE 5.5 Flash Preview | par HIP | preset EXACT del modelo, borrador automático cuando se admite | Presupuesto por rango | [Par y ficheros](docs/models/ernie-5.5-flash-preview/device-pair.md) |
| Nemotron 3.5 Bolt E4B (Q4_K_M; EXL3 para `quality`) | uno, compilación opcional; prefill en par opcional (`STRIX_G4_PAIR=1`) | exacto por defecto; `fast`; `quality` | 128 GB por nodo | GGUF Q4_K_M oficial (no lo replicamos); [pack EXL3](https://huggingface.co/hyukudan/Nemotron-3.5-Bolt-E4B-EXL3); [drafter MTP](https://huggingface.co/hyukudan/Nemotron-3.5-Bolt-E4B-MTP-Drafter) |
| MiniMax H3 (audio + vídeo) | uno o par, compilación opcional | referencia densa; palancas FAST, cada una con su flag | 128 GB por nodo | no publicado por nosotros; origen [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/54472221d27c695fca9621b0c3ed52f06c4af707) ([ficheros](docs/models/minimax-h3/README.md#install-and-run)) |
| MiniMax-H3-Image (int8 o W4A8) | uno o par (`strix-h3-image`), compilación opcional | VAE en GPU; `--parallel sequence` para una imagen, `request` para varias | 128 GB por nodo | no publicado por nosotros; origen [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/0bb149f51e3156ed4b90dd45d5620346bfe1df8f) |

Nuestros pesos en Hugging Face: [huggingface.co/hyukudan](https://huggingface.co/hyukudan). Las réplicas conservan los ficheros de origen; revisiones, nombres de fichero y licencias: [modelos y procedencia](docs/reproduce.md#models-and-provenance).

<a id="discrete-gpu"></a>

Rutas opcionales con RTX PRO 6000 (96 GB): DeepSeek independiente, DeepSeek RTX + par, descarga del prefill de Qwen,
servicio de Qwen y GLM en una tarjeta (borrador). Vea [uso de una GPU discreta](docs/discrete-gpu.es.md).

Cada interruptor, su valor por defecto y cuándo otro hardware quiere otro valor: [toggles](docs/toggles.es.md).
Palancas de calidad opcionales (apagadas por defecto, EXACT sin cambios): [profundidad adaptativa y anticipación selectiva](docs/quality/adaptive-depth.md).

## Resultados

Las mediciones de Strix Halo usan nodos Ryzen AI Max+ 395 con gráficos Radeon 8060S, 128 GB por nodo y el
límite de potencia de fábrica. Un par usa dos nodos unidos por USB4. Cada tabla indica el build medido.
Consulta la [metodología](docs/methodology.es.md) y el [registro de rendimiento](docs/records/best_on_record.md).

### Recibos de Wave 5E (Qwen4-35B-A3B, antes de la fusión)

Estas filas se midieron en el árbol de integración de Wave 5E, antes de fusionarlo, en uno o dos nodos Strix
Halo. No se registraron con ellas el estado de potencia, el kernel en ejecución ni `amdgpu.iommu_perfopt`. La
campaña final en `main` sustituye todas las filas; hasta entonces describen solo ese árbol.

| Qué | Hardware | Referencia | Wave 5E | Cambio | Comprobación |
| --- | --- | ---: | ---: | ---: | --- |
| Prefill en par, prompt de 32.768 tokens, corte 20 por `usb4auto` | Par USB4 | — | 6,339 s (5.169 tok/s) | — | Tokens idénticos a un nodo |
| Prefill en par, prompt de 131.072 tokens, corte 20 por `usb4auto` | Par USB4 | — | 25,376 s (5.165 tok/s) | — | Tokens idénticos a un nodo |
| Traspaso del par, prompt de 32K | Par USB4 | 0,2186 s | 0,2049 s | −6,3 % | 0 errores de transporte, tokens idénticos |
| Traspaso del par, prompt de 128K | Par USB4 | 0,7386 s | 0,7256 s | −1,8 % | 0 errores de transporte, tokens idénticos |
| Router, 16 peticiones mixtas concurrentes, `optimal` frente a `incumbent`, intercalado | 2 réplicas | 129,8 tok/s | 140,6 tok/s (pico 157,6) | +8,3 % | 0 errores; reparto 9/9 frente a 10/8 |
| Router, TTFT p50, misma ejecución | 2 réplicas | 8,07 s | 6,64 s | −17,7 % (arranque en frío −45,8 %) | — |
| Decodificación C1, plegado de la norma de inyección HC, intercalado | 1 nodo | 48,07 tok/s | 48,43 tok/s | +0,7 % | 128/128 tokens iguales |
| Prefill, inyección MoE fusionada (PF-2) | 1 nodo | 10.049 ms | 9.971 ms | −0,8 % | Tokens idénticos |
| Paso MoE enrutado, 16 filas, `rot_lut4+6` frente a `Q4_K_A8` | 1 nodo | 60,95 ms | 56,12 ms | −7,9 % | Solo tiempo del paso; sin validación del modelo |
| Paso MoE enrutado, 32 filas, `rot_lut4+6` frente a `Q4_K_A8` | 1 nodo | 117,33 ms | 103,58 ms | −11,7 % | Solo tiempo del paso; sin validación del modelo |
| Borrador DFlash2, una ronda, borrador rot-lut4 con la cabeza reducida | 1 nodo | 8,6 ms | 3,9 ms | −55 % | 256/256 tokens iguales a la ejecución sin el borrador |

Prefill en un nodo con un build anterior de Wave 5E, como escala: 32K en 10,05 s (3.261 tok/s), 64K en 21,43 s
(3.058 tok/s), 128K en 45,57 s (2.876 tok/s). La relación entre el par y un nodo se toma en la campaña final,
con un solo build.

Dos límites de estos recibos. Las filas de rot-lut miden un paso del kernel, no un modelo en servicio:
`rot_lut4+6` cambia bits y su veredicto de la validación v2 está pendiente. El servicio C8 con un pack enlazado
todavía mostraba entre 7,9 y 11,2 s de expulsiones de memoria del dispositivo en ese árbol, y su corrección
está sin medir.

### Campaña final (2026-12-11)

Nodos Strix Halo (`gfx1151`, 128 GiB UMA cada uno; los pares usan dos cables USB4 Gen3), kernel
`7.4.0-070400rc1-generic`, límites de potencia de fábrica y `0 ms` de expulsiones KFD en las ejecuciones
verificadas. El árbol base es `83c6d0859b` (Wave 5E en `main`); las filas posteriores nombran el pull request que
lleva el cambio medido. Todos los pull requests nombrados abajo
están fusionados en `main`.

#### Qwen4-35B-A3B

Un nodo salvo indicación. Decodificación C1 greedy con el borrador por defecto.

| Medición | Código | JSON | Prosa |
| --- | ---: | ---: | ---: |
| Decodificación C1, MTP sin flags, `Q4_K` (tok/s) | 154,2 | 160,9 | 72,6 |
| Decodificación C1, DFlash2 con el pack objetivo `rot_lut4+6` (16,2 GiB), TURBO (tok/s) | 154,4 *(B8)* | 161,6 *(B8)* | 90,4 *(con #1455)* |
| C8 en servicio, `Q4_K_A8` (tok/s) | 237,2 *(C1 Edit 260,4)* | 238,5 | 189,1 |
| C8 en servicio, `rot_lut4+6` en TURBO (tok/s) | 233,4 *(C1 Edit 273,2)* | 227,0 | 190,4 |

| Medición | Valor |
| --- | ---: |
| Prefill, un nodo, 32K / 64K / 128K (tok/s) | 3.324 / 3.034 / 2.824 *(TURBO en `83c6d0859b`; con el prefill MTP de Wave 5F, #1455: 3.315 / 3.134 / 2.917; FAST 2.539 / 2.408 en 32K / 64K)* |
| Prefill, par USB4, 32K / 64K / 128K (tok/s) | 5.150 / 5.279 / 5.137 *(TURBO en `83c6d0859b`; mejores recibos de Wave 5E: 5.169 en 32K y 5.165 en 128K)* |
| Prefill, relación entre el par y un nodo en `83c6d0859b`, 32K / 64K / 128K | 1,55× / 1,74× / 1,82× |
| C8 en servicio con `rot_lut4+6`, tiempo de expulsiones de memoria del dispositivo (s) | 0,00 *(17,35 GiB de page cache liberados)* |
| Veredicto de la validación v2 de `rot_lut4+6` en TURBO | pendiente *(paridad greedy 256/256; sonda de filas con 0 bytes PASS)* |
| Paso MoE enrutado, 16 / 32 filas, `rot_lut4+6` frente a `Q4_K_A8` (ms) | 56,12 / 103,58 frente a 60,95 / 117,33 *(microbench; 0 bytes distintos)* |
| Router, dos réplicas, C16: agregado / TTFT p50 / TTFT p90 | 62,5 chunks/s / 0,006 s / 7,46 ms *(p90 −14,8 % frente a `incumbent`; 32/32 ok)* |
| Torre de visión en la GPU, codificación de una imagen (ms) | 0,54–1,51 *(torre HIP compartida, cos = 1,000000; imagen HTTP de Inkling de extremo a extremo 1.027 ms)* |

#### Palancas activadas por defecto desde Wave 5F

Cada palanca tiene su propio interruptor de apagado (`=0`) y queda apagada con `--baseline`. Las filas EXACT
conservan todos los bits (mismos ids de token y logits que con el interruptor apagado); las filas FAST superaron
`gate_v2.py` frente a la ruta exacta del mismo motor.

| Modelo | Hardware | Palanca | Perfiles | Cambio medido | Evidencia | Estado |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | 1 nodo | Grafo HIP del borrador DFlash2 (`STRIX_DFLASH_GRAPH`) | todos | 79,25 → 80,41 tok/s (+1,47 %) | Bit a bit; `captures=1`, 51/51 lanzamientos reproducidos | Grafo #1466 fusionado; enlace de Qwen4 #1468 fusionado |
| Qwen4-35B-A3B | 1 nodo | Ventana de verificación MTP residente (`STRIX_MTP_RESIDENT_WINDOW`) | todos | 90,30–90,45 → 91,58–91,59 tok/s (+1,34 %) | Bit a bit | #1471 fusionado |
| DeepSeek V4.1 Flash | Par USB4 | Tope de ventana MoE del prefill en 16.384 filas (`STRIX_DS41_PREFILL_MOE_WINDOW_CAP`, `8192` = el anterior) | todos | +1,09 % de prefill en 32,5K | Bit a bit | #1462 fusionado |
| DeepSeek V4.1 Flash | Par USB4 | Descubrimiento del pack trellis mix-B junto al checkpoint | todos | — | Procedencia del pack informada al arrancar | #1463 fusionado |
| GLM-5.3 Flash | Par USB4 | Recorte MTP del prompt (`STRIX_GLM_PF_MTP_TRIM`) | EXACT, FAST, TURBO | +3,23 % de prefill | Bit a bit | #1461 fusionado |
| GLM-5.3 Flash | Par USB4 | División del índice en el prefill (`STRIX_GLM_PF_IDX_SPLIT`) | EXACT, FAST, TURBO | +1,09 % de prefill | Bit a bit | #1472 fusionado |
| GLM-5.3 Flash | Par USB4 | Cable BF16 en el prefill (`STRIX_GLM_PF_WIRE_BF16`) | FAST, TURBO | ver la tabla de prefill | validación v2 PASS, 2.295 filas: replay KL 0,00002, top-1 99,87 %; libre KL 0,00421, top-1 97,95 % | #1470 fusionado |
| MiniMax M3.1 Flash | Par USB4 | Cable BF16 en la decodificación (`STRIX_MM_DECODE_WIRE_BF16`) | FAST, TURBO | HTTP C1 17,16 → 19,73 tok/s (+15,0 %); C8 46,94 → 48,48 tok/s (+3,3 %) | validación v2, 1.020 filas: replay KL 0,00420, top-1 99,71 %; el brazo libre pasa con el suelo nulo (KL 0,422 frente a un nulo de un ulp de 0,677, top-1 83,2 % frente a 78,6 %) | #1474 fusionado |
| Hy4-flash | Par USB4, TP2 | MTP exacto en HTTP `--tp2` (`STRIX_HY4_TP_SERVE_SPEC`) | todos | 21,18 → 31,26 tok/s (+47,6 %), medianas | Mismos tokens que `--no-mtp` | #1473 fusionado |
| DeepSeek V4.1 Flash | Par USB4 | Codificador de flujo W4A4 bit a bit en `moe_core` / `core` compartidos: malla 3D, `block_run8` para Q2_K / IQ2_XXS, división A4 filtrada, FWHT con DPP Wave32 | EXACT, FAST, TURBO | Microbench de 192 expertos 66,36 → 46,48 ms (1,428×, 83,2 → 118,8 GB/s); prefill W4A4 32,5K estable 1.972,7 → 2.053,5 tok/s (+4,1 %), búsqueda de paso en frío 43,37 → 37,38 s (−5,99 s, +16,0 %) | Bit a bit: 0 / 4.718.592 discrepancias en el oráculo de bordes construido; `logits_fnv be9dbf8f6c17828c` idéntico | #1475 fusionado |
| Inkling 2 Mini | 1 y 2 nodos | El preset `turbo-wide` conserva la profundidad adaptativa C1 y la atención rápida del prefill | TURBO | +14,6 % en C16 con dos nodos; +41,2 % de prefill en 35K | Preset TURBO | #1460 fusionado |

#### Los demás modelos principales

| Modelo | Hardware | Pesos | Medición | Valor |
| --- | --- | --- | --- | ---: |
| DeepSeek V4.1 Flash | Par USB4 | expertos `Q2.gguf` + denso trellis mix-B | Prefill 32,5K, EXACT | ~1.257 tok/s |
| DeepSeek V4.1 Flash | Par USB4 | igual | Prefill 32,5K, FAST (expertos A8, tope de ventana 16.384) | 1.881–1.887 tok/s |
| DeepSeek V4.1 Flash | Par USB4 | igual | Prefill 32,5K, expertos W4A4 opcionales (`STRIX_MOE_EXPERT_GEMM=w4a4`) con la caché residente de códigos, `--repeat 3` | 2.038,7–2.053,5 tok/s estables *(15,83–15,94 s; búsqueda de paso en frío 37,38 s; `logits_fnv be9dbf8f6c17828c` idéntico con el cambio de codificador de #1475; antes 1.945–1.973 tok/s)*; opcional, cambia bits frente a A8, validación pendiente; #1469 + #1475 fusionados |
| GLM-5.3 Flash | Par USB4 | EXL3 4,05 bpw | Prefill 32,5K, FAST | 935,9 tok/s *(árbol con las palancas GLM de arriba; recibo FAST anterior 580,6)* |
| GLM-5.3 Flash | Par USB4 | `fast_i4` | Prefill 32,5K, FAST | 952,5 tok/s *(mismo árbol; +64,1 % sobre 580,6)* |
| MiniMax M3.1 Flash | Par USB4 | EXL3 3,06 bpw | Decodificación HTTP, prosa de 128 tokens, sin borrador, `--profile fast`, C1 / C8 | 19,73 / 48,48 tok/s *(con #1474)* |
| Hy4-flash | Par USB4, TP2 | `Q4_K_M` | Decodificación HTTP, `strix-serve --profile fast -- --tp2`, MTP | 31,26 tok/s *(con #1473)* |
| Hy4-flash | Par USB4, TP2 | `Q4_K_M` | CLI, prompt de 4.096 tokens, MTP: decodificación / prefill | 67,2–69,5 / 740–754 tok/s |
| Nemotron 3.5 Bolt E4B (motor Gemma 4) | Par USB4 | `Q4_K_M` | Prefill 2K / 8K / 32,5K, FAST, par opcional (`STRIX_G4_PAIR=1`), CLI en frío, corte de 12 capas | 6.735 / 7.988 / 7.420 tok/s *(1,33× / 1,64× / 1,70× sobre un nodo; mismos IDs de token; `32002058e6`)* |
| ERNIE 5.5 Flash Preview | Par USB4, corte por capas | — | Decodificación C1, `--draft auto` (DSpark, 5,08 tokens por pase en código), código / prosa | 22,40 / 21,05 tok/s *(mismos tokens que sin borrador)* |

Filas anteriores de la misma campaña, FAST con sus ajustes por defecto.

| Modelo | Hardware | Decodificación C1 (tok/s) | C8 en servicio (tok/s) | Prefill 32K (tok/s) |
| --- | --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | Par USB4 | 77,7 *(Edit)* / 36,9 *(Prosa)* | 139,8 *(Edit)* / 146,1 *(Prosa)* | 1.269,1 *(caliente, 32,5K, antes de #1462)* |
| MiniMax M3.1 Flash | Par USB4 | 26,2 *(Edit)* / 20,1 *(Prosa)* | 98,8 *(Prosa)* / 71,8 *(Edit)* | 680,5 *(32,5K)* |
| GLM-5.3 Flash | Par USB4 | 36,2 *(Prosa)* | 72,9 *(Prosa e2e)* | 580,6 *(32,5K; 8K: 616)* |
| ERNIE 5.5 Flash Preview | Par USB4 | 17,98 *(sin flags, con #1456)* | 16,46 *(sin flags e2e, 8 slots)* | 120,1 *(rank 0 exacto, 32,5K)* |
| Hy4-flash | 1 nodo | 23,2 | 46,6 *(e2e, +20 % frente a exact)* | 688,7 *(32,5K)* |
| Nemotron 3.5 Bolt E4B (motor Gemma 4) | 1 nodo | 205,6 *(2K MTP)* / 73,9 *(8K)* | 250,1 *(`--streams 8`)* | 4.345,1 *(32,5K; 2K: 4.906,9)* |
| Inkling 2 Mini | 1 nodo | 51,7 | 240,1 *(FAST)* / 316,5 *(TURBO)* | 1.889,2 *(35K)* |

### Resultados en main fusionado, 2026-11-30

Las tablas siguientes son los últimos recibos tomados sobre `main` fusionado. Son anteriores a Wave 5E y al
enlace de Qwen4.

### Strix Halo (HIP)

#### Decodificación HTTP con una petición

Medido en `697e0a9296`, 2026-11-30. FAST con sus ajustes por defecto. Una petición HTTP (C1), hasta 256
tokens de salida en modo voraz, tras el calentamiento. La tasa excluye el tiempo hasta el primer token
(TTFT). Cada triplete sigue el orden de los tamaños de prompt.

| Modelo | Hardware | Contenido | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | Código | DSpark | 1,796 / 6,348 / 21,249 | 60.2 / 54.4 / 59.1 | 24.6 / 24.6 / 24.6 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | Prosa | DSpark | 1,745 / 6,260 / 24,151 | 50.7 / 52.6 / 54.2 | 24.7 / 24.4 / 24.5 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | Chat | DSpark | 1,716 / 6,601 / 24,778 | 31.8 / 31.7† / 35.4 | 24.7 / 24.7† / 24.7 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | Código | MTP | 1,695 / 6,062 / 19,829 | 42.6 / 38.5 / 39.3 | 25.9 / 25.5 / 25.2 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | Prosa | MTP | 1,813 / 6,377 / 24,390 | 45.7 / 41.2 / 42.9 | 25.8 / 25.5 / 25.1 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | Chat | MTP | 1,781 / 6,717 / 25,017 | 39.5 / 36.5 / 32.8 | 25.9 / 25.5 / 25.2 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | Código | DSpark | 1,879 / 6,281 / 20,385 | 28.1 / 29.3 / 24.1 | 26.9 / 29.0 / — |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | Prosa | DSpark | 1,877 / 6,294 / 23,731 | 39.0 / 27.2 / 26.1 | 28.0 / 27.2 / — |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | Chat | DSpark | 1,852 / 6,635 / 24,360 | 27.7 / 23.2 / 22.3 | 25.6 / 23.3 / — |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | Código | MTP | 1,879 / 6,486 / 21,153 | 34.8 / 55.8 / 45.9 | — / — / — |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | Prosa | MTP | 1,951 / 6,631 / 25,155 | 42.2 / 51.6 / 39.6 | — / — / — |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | Chat | MTP | 1,921 / 7,000 / 25,835 | 37.8 / 37.0 / 37.3 | — / — / — |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | Código | Auto | 2,074 / 7,974 / 27,121 | 38.5 / 39.7 / 37.0 | 36.9 / 35.5 / 32.2 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | Prosa | Auto | 2,030 / 7,180 / 27,498 | 43.1 / 42.8 / 40.5 | 36.9 / 35.6 / 32.1 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | Chat | Auto | 1,990 / 7,575 / 28,229 | 35.9 / 34.4 / 34.0 | 36.9 / 35.6 / 32.0 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Código | MTP | 1,998 / 7,036 / 23,454 | — / — / 65.4 | — / — / 35.5 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Prosa | MTP | 1,872 / 6,534 / 24,856 | 132.4 / 119.3 / 99.9 | 72.7 / 65.0 / 63.2 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Chat | MTP | 1,849 / 6,902 / 25,535 | 71.9† / 63.4 / 44.2† | 48.9† / 42.2 / 30.9† |

† DeepSeek chat de 6,601 tokens: 245 tokens de salida. Nemotron chat de 1,849 / 25,535 tokens: 228 / 245
tokens de salida. El código de 1,998 / 7,036 tokens terminó tras 120 / 12 tokens de salida. El brazo
plano usó `--draft off`.

#### Decodificación por CLI

Medido en `697e0a9296`, 2026-11-30. CLI en FAST con sus ajustes por defecto, una petición y hasta 256
tokens de salida. Hy4 usa BASE como referencia. Prompts de prosa.

| Modelo | Hardware | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | MTP | 2,048 / 8,192 / 32,500 | 40.6 / 48.0 / — | 23.3 / 23.8 / 23.6 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | 1 nodo | MTP | 2,048 / 8,192 / 32,500 | 51.2 / 39.0 / 39.0 | 14.2 / 13.9 / 13.1 |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | 1 nodo | Draft | 2,048 / 8,192 / 32,500 | 24.9 / 25.3 / 26.8 | 17.0 / 17.0 / 16.9 |

Medido en `42fd3c3f7e`, 2026-11-30. CLI en FAST con sus ajustes por defecto, una petición y hasta 128
tokens de salida. Hy4 usa BASE como referencia.

| Modelo | Hardware | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | 1 nodo | MTP | 2,048 / 8,192 | 36.6 / 38.0 | 14.2 / 13.9 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | Par USB4 | MTP | 2,048 / 8,192 | 43.8 / 42.1 | — |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | 1 nodo | Draft | 2,048 / 8,192 | 23.9 / 24.1 | 17.0 / 17.0 |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | Par USB4 | Draft | 2,048 / 8,192 | 31.1 / 28.6 | — |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | MTP | 2,048 / 8,192 | 40.0 / 34.6 | — |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | DSpark | 2,048 / 8,192 | 52.0 / 44.4 | — |

Escalado del par frente a un nodo con el draft por defecto, en el orden de los prompts. Qwen3.8-27B 1.20× / 1.11×. Hy4-flash 1.30× / 1.19×.

#### Prefill en Strix Halo

Medido en `42fd3c3f7e`, 2026-11-30. FAST con sus ajustes por defecto salvo donde figura TURBO. Los pares
medidos usaron transporte USB4 host-only en la configuración 2bq. Las filas CLI de 32,500 tokens proceden
de una sola ejecución. En HTTP se descartó el calentamiento.

| Modelo | Hardware | Ruta | Perfil | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 322.5 / 1,202.2 (variable) · 1,895.5 / 1,897.1 · 1,566.6 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 707.2 / 646.5 / 557.7 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b/README.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 908.0 / 1,057.4 / 968.5 |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 822.3 / 782.3 / 735.5 |
| [Hy4-flash](docs/models/hy4-flash/README.es.md) | Par USB4 | CLI (capas) | FAST | 2,048 / 8,192 / 32,500 | 818.0 / 1,354.1 / 1,326.3 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 785.7 / 1,681.7 / 1,522.3 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 721.1 / 913.3 / 634.0 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 319.0 / 720.1 / 720.7 |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | Par USB4 | CLI (capas) | FAST | 2,048 / 8,192 / 32,500 | 368.4 / 566.4 / 594.8 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 3,969.6 / 3,888.9 / 3,487.1 |
| [Ruta Gemma 4](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 | 5,068.3 / 4,950.7 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | HTTP | FAST | 2,280 / 9,116 / 35,170 | 1,859.6 / 2,251.9 / 1,920.9 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | HTTP | TURBO | 2,280 / 9,116 / 35,170 | 2,131.9 / 2,441.8 / 2,076.9 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | HTTP | FAST | 2,136 | 929.0 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | HTTP | FAST | 1,971 | 695.7 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | HTTP | FAST | 2,037 | 698.0 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | HTTP | FAST | 1,923 | 307.1 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | HTTP | FAST | 2,118 | 3,634.9 |

Escalado del par frente a un nodo, en el orden de los tamaños de prompt de la tabla. Qwen3.8-27B 1.28× / 1.64× / 1.74×. Hy4-flash 0.99× / 1.73× / 1.80×.

ERNIE usó prompts sintéticos de tokens repetidos.

La fila CLI de Qwen Flash muestra las repeticiones por longitud de prompt. A 2,048 tokens, la tasa varió
según el estado de la caché de páginas. Para el par se requiere una medición con el despliegue admitido.

#### Resultados HIP adicionales

Mediciones del 2026-11-30 con HIP en los nodos Strix Halo y con los límites de potencia de fábrica indicados arriba.
[Cargas y detalles de validación](docs/performance.md#hip-results-from-2026-11-30).

| Modelo o ruta | Resultado | Revisión |
| --- | --- | --- |
| Nemotron 3.5 Bolt E4B (motor Gemma 4), prefill FAST | 6.735 / 7.988 / 7.420 tok/s en par (`STRIX_G4_PAIR=1`), 1,33× / 1,64× / 1,70× frente a un nodo con 2.048 / 8.192 / 32.500 tokens (CLI en frío, corte de 12 capas). Coincidieron todos los IDs de salida. | `32002058e6` |
| Inkling 2 Mini, prefill EXACT | 1,53× / 1,54× en par frente a un nodo con 9.116 / 35.170 tokens y el mismo tamaño de bloque. Coincidieron los IDs y los logits. | `50bac8809f` |
| GLM-5.3 Flash, verificación KDA en par | +3,3 % de rendimiento de decode MTP, de 40,24 a 41,59 tok/s con 2.048 tokens de entrada en FAST. KDA conserva el orden de reducción EXACT. | `a069b7a8ec` |
| ERNIE 5.5 Flash Preview, decode EXACT en par | De 72,1 a 65,4 ms/token a 2K con `--tp` explícito y sin borrador. El prefill a 2K tardó 29,8 s con reparto por capas y 46,3 s con `--tp`. | `d05c49dba7` |
| KV paginada de contexto largo, HIP | Identidad PASS para lecturas paginadas y anchos de partición del decode hasta la posición 131.071. | `c53a627c10` |
| Qwen3.8-27B, prefill solo K/V | Identidad PASS en las rutas ancha, estrecha, flash attention y MTP probadas. | `2995761a3b` |
| USB4 GPU-direct, ruta por tamaño | `usb4gpu` selecciona el host hasta 64 KiB, dos anillos de GPU hasta 1 MiB, el host hasta su capacidad y después ambas rutas. Se aplica si el host ofrece más de 1 MiB. | `ce629ec233` (valor predeterminado), `42fd3c3f7e` (A/B) |

#### Cohortes HTTP en Strix Halo

Medido en `42fd3c3f7e`, 2026-11-30. FAST con sus ajustes por defecto. C indica clientes concurrentes.
Tasas agregadas en tok/s de pared, incluido TTFT, con hasta 128 tokens por petición tras el
calentamiento. Se usaron prompts cortos y las plazas indicadas.

| Modelo | Hardware | Servidor | C1 | C2 | C4 | C8 | C16 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | 1 nodo | `--http-batch 8` | 31.8 | 45.7 | 62.1 | 75.7 | 59.9 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | 1 nodo | Plazas automáticas, contexto de 8,192 | 29.4 | 31.5 | 38.0 | 44.3 | 50.6 |
| [Nemotron 3.5 Bolt E4B](docs/models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Ruta por cohortes | 130.3 | 122.9 | 186.7 | 214.9 | 219.3 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1/README.es.md) | Par USB4 | 8 plazas, contexto de 8,192 | 37.5 | 44.7 | 48.9 | 67.0 | 67.4 |
| [GLM-5.3 Flash](docs/models/glm-5.3/README.es.md) | Par USB4 | Ruta por cohortes | 27.9 | 33.3 | 36.8 | 40.5 | 40.5 |
| [MiniMax M3.1 Flash](docs/models/minimax-m3.1/README.es.md) | Par USB4 | 8 plazas | 20.4 | 29.4 | 41.8 | 57.6 | 58.3 |
| [ERNIE 5.5 Flash Preview](docs/models/ernie-5.5-flash-preview/device-pair.md) | Par USB4 | 1 plaza, serializado | — | — | — | 16.7 | — |

### RTX PRO 6000 (CUDA)

#### Decodificación HTTP con una petición

Medido en `697e0a9296`, 2026-11-30. RTX PRO 6000, límite de potencia de 522 W. FAST con sus ajustes por
defecto, HTTP C1, una plaza, contexto máximo de 34,816 tokens y 256 tokens voraces por petición tras el
calentamiento. El decode excluye TTFT. Inkling usó el ejecutable compilado en `4598ff4edc`, con el mismo código
CUDA que `697e0a9296`. Qwen Flash usó el paquete de pesos GSQ-RCO-IQ3_S.

| Modelo | Contenido | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Código | Auto | 2,074 / 7,974 / 27,121 | 87.6 / 88.7 / 61.0 | 88.4 / 78.3 / 56.9 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Prosa | Auto | 2,030 / 7,180 / 27,498 | 96.4 / 85.2 / 60.1 | 88.5 / 79.4 / 56.6 |
| [Inkling 2 Mini](docs/models/inkling2-mini/README.md) | Chat | Auto | 1,990 / 7,575 / 28,229 | 90.7 / 80.7 / 58.9 | 88.6 / 78.8 / 55.8 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | Código | MTP | 1,879 / 6,486 / 21,153 | 134.1 / 127.9 / 130.2 | 90.9 / 93.5 / 94.7 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | Prosa | MTP | 1,951 / 6,631 / 25,155 | 147.4 / 155.1 / 142.9 | 99.4 / 104.0 / 85.4 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8/README.es.md) | Chat | MTP | 1,921 / 7,000 / 25,835 | 138.9 / 128.7 / 121.4 | 92.0 / 88.3 / 80.3 |

#### Decodificación por CLI de Qwen3.8-27B

Medido en `4598ff4edc`, 2026-11-30. Qwen3.8-27B, CLI en una RTX PRO 6000, límite de 522 W. FAST con sus
ajustes por defecto, una petición, prompts de 129 tokens y 256 tokens voraces de salida. Las dos
repeticiones MTP conservaron la salida serial.

| Contenido | Serial (tok/s) | MTP por defecto (tok/s) |
| --- | ---: | ---: |
| Código | 84.9 | 269.3 / 276.0 |
| Prosa | 85.9 | 159.4 / 160.9 |
| Razonamiento | 85.9 | 238.1 / 241.5 |

Medido en `bfc66c472d`, 2026-11-30. Qwen3.8-27B, CLI C1 en una RTX PRO 6000 a 522 W, 256 tokens de
salida. Las celdas con dos valores son repeticiones. Los modos se indican por columna.

| Perfil | Contenido | MTP + wide (tok/s) | Serial (tok/s) | MTP (tok/s) |
| --- | --- | ---: | ---: | ---: |
| FAST | Código | 287.25 / 288.62 | — | — |
| FAST | Prosa | 171.07 / 171.48 | — | — |
| FAST | Razonamiento | 267.44 / 267.81 | — | — |
| FAST | JSON | 590.77 / 595.22 | 84.36 | 399.02 / 397.74 |
| FAST | Edición | 838.57 / 834.97 | 85.76 | 733.10 / 729.17 |
| EXACT | Código | — | 84.07 | 276.10 / 273.92 |
| EXACT | Prosa | — | 86.79 | 159.76 / 162.83 |

#### Decodificación por CLI de Inkling 2 Mini

Medido en `bfc66c472d`, 2026-11-30. Inkling 2 Mini por CLI en una RTX PRO 6000 a 522 W.
EXACT, una petición y 256 tokens voraces de salida. Las dos repeticiones usaron `STRIX_MOE_TAIL=1`.

| Contenido | Prompt (tokens) | Draft activo (tok/s) | Draft desactivado (tok/s) |
| --- | ---: | ---: | ---: |
| Código | 656 | 178.6 / 178.5 | 102.6 / 102.4 |
| Prosa | 42 | 117.1 / 117.5 | 122.3 / 122.0 |

#### Prefill en RTX

Medido en `bfc66c472d`, 2026-11-30. Qwen3.8-27B en una RTX PRO 6000 a 522 W. CLI FAST4 con la ruta de
prefill `large`. Última repetición en caliente.

| Prompt (tokens) | Prefill (tok/s) | Tiempo (s) |
| --- | ---: | ---: |
| 2,048 | 13,505.6 | 0.152 |
| 8,192 | 13,747.0 | 0.596 |
| 32,768 | 11,897.9 | 2.754 |

Medido en `bfc66c472d`, 2026-11-30. Qwen3.8-Flash-Next en una RTX PRO 6000 a 522 W. HTTP FAST en caliente
con cuatro plazas y el paquete GSQ-RCO-IQ3_S.

| Prompt (tokens) | Prefill (ms) | Prefill (tok/s) | TTFT del cliente (s) |
| --- | ---: | ---: | ---: |
| 2,048 | 457.3 | 4,478 | 0.490 |
| 8,192 | 1,427.8 | 5,738 | 1.458 |
| 32,768 | 5,603.8 | 5,847 | 5.663 |

#### Cohortes HTTP de Qwen Flash

Medido en `bfc66c472d`, 2026-11-30. Qwen3.8-Flash-Next, una RTX PRO 6000 a 522 W, HTTP con cuatro plazas,
contexto máximo de 34,816 tokens y hasta 128 tokens de salida. Prosa en caliente con la ruta por defecto
de cada perfil. C1 es la media de decode con prompts de 1,024 tokens y C8 es la tasa agregada desde el
primer token del último cliente.

| Perfil | C1 (tok/s) | C8 (tok/s) |
| --- | ---: | ---: |
| EXACT | 76.8 | 294.6 |
| FAST | 132.2 | 610.0 |
| TURBO | 138.4 | 611.2 |

<details>
<summary>Evaluación histórica de perfiles en Strix Halo</summary>

Mediciones del 2026-11-25 sobre `main` en la revisión `ca2de6ae8`, en AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S,
128 GB por nodo), con un build HIP Release por nodo (GCC 15.2, HIP clang 24.0, ROCm 10.1, Linux 7.4 con el `amdgpu` del
kernel). Un par son dos nodos unidos por USB4 que ejecutan el mismo binario. Los límites de potencia son los de fábrica del
nodo; el reloj y la potencia de la GPU se muestrearon en cada petición: los prefills largos fueron a 1,950–2,900 MHz y
120–150 W por nodo.
No se fijó ninguna palanca a mano: decide `--profile exact|fast|turbo`, y cada ejecución imprimió su configuración efectiva.
Los prompts son texto real en inglés (un conjunto de documentos cortos más un documento del proyecto). El número de tokens
depende del tokenizador y se indica por fila. Cada motor y tier se cargó una vez; "a / b" son dos repeticiones sobre ese
servidor residente (o dos procesos CLI). Cada petición larga empezó por debajo de 70 °C. Un segundo valor más bajo se debe a
que un nodo mantiene un reloj de GPU menor tras unos dos minutos de carga sostenida; los recibos dan el reloj por petición.
El decode es una petición (B1), voraz, en el modo de decode por defecto del motor, 128 tokens tras un prompt de chat corto
salvo que se indique otra cosa. Las ejecuciones EXACT repitieron los mismos ids; las filas FAST y TURBO indican lo que imprime
su perfil (estado de calificación o las identidades FAST que aplica). Consulte las condiciones en
[metodología](docs/methodology.es.md).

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

Para la cualificación específica de cada ruta, consulta el
[servicio en cohorte](docs/engine/scheduling/multi-request-cohort.md#shared-serving-decoder) y la
[precisión de KV](docs/architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).

<a id="hardware"></a>

## Otro hardware

El planificador reserva la memoria medida del dispositivo para KV del contexto
solicitado, workspace y formatos/topologías compatibles antes de cargar. Consulte
[despliegue en otro hardware](docs/deployment.es.md) para inspección, ejemplos TOML,
API de orquestación y límites actuales, incluidos los runtimes INT4 pendientes.

## Entrada de imágenes

Un único runtime de visión compartido sirve a todas las familias y un modelo solo aporta un adaptador.
DeepSeek V4.1 en el par de dos nodos es la ruta que se ha ejecutado en el dispositivo. Acepta imágenes en chat
completions al estilo OpenAI: añada una parte `image_url` a un mensaje de usuario. Está desactivada por
defecto. Arranque el servidor con `--vision <GGUF de visión>` en el rank 0, junto con `--prefill-path device`.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Describe this image."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]}]}'
```

Límites: solo PNG y JPEG; se rechazan las imágenes que superan el presupuesto de filas, el vídeo y las
peticiones con imagen y `session_id`. `strix-serve --vision FILE` pasa la torre a los servidores de Qwen4,
GLM-5.3 e Inkling 2 Mini. Esos enlaces superan sus tests de host y todavía necesitan su ejecución en el
dispositivo, así que trátelos como borradores. MiniMax, ERNIE, Nemotron y Hy4-flash no aceptan imágenes.
Detalles: [entrada de imágenes](docs/engine/vision.es.md) · [adaptadores](docs/engine/vision-adapters.md).

## Cómo funciona

- Un núcleo de kernels compartido: lectores GGUF y EXL3, kernels de matrices cuantizadas, atención, el planificador de
  memoria y los recibos. El núcleo no conoce ningún modelo.
- Cada familia de modelos es un módulo con su propio contrato, recorrido de capas, plan y compuertas
  ([familias de modelos](docs/models/model-families.md)).
- El motor elige kernels según el número de filas en vuelo. El decode de una fila lee los pesos más pequeños.
  La verificación ancha y el prefill usan las rutas de matrix cores y de enteros ([regla de régimen](docs/toggles.es.md#la-regla-de-régimen)).
- La decodificación especulativa (MTP, DSpark) mantiene el contrato exacto.
- El par usa USB4 directo para el paralelismo de tensores (TP2) o el reparto por etapas según el motor ([par](docs/pair.es.md)).
- Cada palanca activada por defecto tiene un interruptor de apagado, y su evidencia queda registrada ([optimizaciones](docs/optimizations.md)).
- Añadir un modelo: [docs/engine/adding-a-model.es.md](docs/engine/adding-a-model.es.md).
- Mapa de los núcleos compartidos y qué modelo usa cada uno: [docs/engine/shared-cores.es.md](docs/engine/shared-cores.es.md).
- Formato de pesos de pocos bits propio para Strix Halo: [rot-lut4 / rot-lut6](docs/formats/rot-lut.es.md) (filas rotadas,
  tabla de niveles por matriz, tiers de cuarto de octava, packs ligados al checkpoint). Las herramientas de packs, los
  kernels y los enlaces opcionales con los motores ya están; falta la compuerta de calidad.

La especulación verificada incluye un selector de drafter por régimen en las rutas
compatibles. Consulta el [selector](docs/architecture/09-speculative-decoding.md#per-regime-drafter-selector)
y los [perfiles por modelo](docs/toggles.md#profiles-and-automatic-admission).

## Documentación

| Tema | Documentos |
|---|---|
| Inicio | [primeros pasos](docs/getting-started/README.es.md) · [referencia del motor](docs/getting-started/engine-reference.md) · [reproducir](docs/reproduce.md) |
| Modelos | [Qwen4](docs/models/qwen4-35b-a3b.md) · [Inkling 2 Mini](docs/models/inkling2-mini/README.md) · [ERNIE](docs/models/ernie-5.5-flash-preview/device-pair.md) · [Qwen Flash-Next](docs/models/qwen3.8/README.es.md) · [Qwen 27B](docs/models/qwen3.8-27b/README.md) · [Hy4-flash](docs/models/hy4-flash/README.es.md) · [DeepSeek](docs/models/deepseek-v4.1/README.es.md) · [MiniMax](docs/models/minimax-m3.1/README.es.md) · [GLM](docs/models/glm-5.3/README.es.md) · [Nemotron](docs/models/nemotron-3.5-bolt-e4b/README.es.md) · [MiniMax H3](docs/models/minimax-h3/README.es.md) · [familias](docs/models/model-families.md) |
| Par y servicio | [par](docs/pair.es.md) · [router](docs/router.es.md) · [inferencia en dos nodos](docs/engine/serve/two-node.md) · [configuración del par](docs/pair-setup.es.md) · [servicio](docs/serving.es.md) · [GPU discreta](docs/discrete-gpu.es.md) |
| Formatos de pesos | [rot-lut4 / rot-lut6](docs/formats/rot-lut.es.md) · [formatos de pesos](docs/engine/weight-formats.md) · [códec trellis (EXL3)](docs/engine/kernels/trellis-codec.md) · [packs calibrados de pocos bits](docs/engine/lowbit-calibration.md) |
| Interruptores | [toggles](docs/toggles.es.md) · [optimizaciones](docs/optimizations.md) ([JSON](docs/optimizations.json)) |
| Números | [rendimiento](docs/performance.md) · [ganancias medidas](docs/measured-gains.es.md) · [metodología](docs/methodology.es.md) |
| Internos | [arquitectura](docs/architecture/README.md) · [núcleos compartidos](docs/engine/shared-cores.es.md) · [registro de decisiones](docs/decisions/decision-register.md) · [estado de implementación](docs/reference/implementation-status.md) · [fuentes](docs/reference/sources-ledger.md) |
| Índice | [índice completo de la documentación](docs/README.md) · [AGENTS.md](AGENTS.md) |

<a id="related-repositories"></a>

## Repositorios relacionados

- [strix-halo-usb4-driver](https://github.com/hyukudan/strix-halo-usb4-driver): la serie de parches de Linux que convierte
  los controladores USB4 de Strix Halo en el enlace directo entre los dos nodos.
- [strix-trellis](https://github.com/hyukudan/strix-trellis): la biblioteca de cuantización trellis (estilo EXL3)
  usada para los pesos densos de DeepSeek y la inferencia de MiniMax.
- [TensorMeld](https://github.com/hyukudan/tensormeld): colocación y enrutamiento entre nodos y GPU; su router
  sirve las réplicas de Qwen.
- [tierstream](https://github.com/hyukudan/tierstream): streaming de expertos por niveles entre VRAM, memoria de host fijada
  y NVMe, usado por la ruta de DeepSeek en RTX independiente.

<a id="license"></a>

## Licencia

El código fuente del motor se distribuye bajo la **[Apache License 2.0](LICENSE)**, excepto el módulo del kernel de Linux
en `lab/direct_gpu_stream/kernel/`, que es **GPL-2.0-only** como debe serlo el código del kernel de Linux (sus textos
de licencia se conservan en ese directorio). El código adoptado de otros proyectos conserva su licencia y avisos originales. Los pesos
de los modelos se distribuyen bajo sus propias licencias. **Built with MiniMax M3.1-Flash**; la licencia de su modelo
es no comercial por defecto. Conserve los avisos del modelo y de la conversión y revise los términos aplicables. Las referencias de terceros usadas para los formatos y la semántica de los modelos
se enumeran con sus licencias en [docs/reference/sources-ledger.md](docs/reference/sources-ledger.md).
