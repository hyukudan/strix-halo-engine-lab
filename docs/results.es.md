# Resultados de rendimiento de Strix

[English](results.md) · [Español](results.es.md) · [Inicio del proyecto](../README.es.md#results)

Campañas de medición publicadas, con sus revisiones y condiciones originales.
El rendimiento de prefill mide el procesamiento del prompt. El decode mide la generación.
C indica el número de clientes concurrentes. Cada tabla define su intervalo de medición cuando consta en el registro.
Consulta la [metodología](methodology.es.md), las [instrucciones de reproducción](reproduce.md) y el
[registro de récords](records/best_on_record.md), que mantiene su propio historial por régimen.

## Campaña del 2026-12-11

Nodos Strix Halo (`gfx1151`, 128 GiB UMA cada uno; los pares usan dos cables USB4 Gen3), kernel
`7.4.0-070400rc1-generic`, límites de potencia de fábrica y `0 ms` de expulsiones KFD en las ejecuciones
verificadas. La revisión base es `83c6d0859b` en `main`. Las filas que citan un PR
identifican el cambio medido y fusionado. Los registros históricos que conservan su propia revisión se
identifican en la tabla. El valor de `amdgpu.iommu_perfopt` no consta en el resumen publicado.
La campaña se publicó en el PR #1476 (`8bfd754159`).

### Qwen4-35B-A3B

Un nodo salvo indicación. La generación C1 es voraz y el perfil HIP nativo sin opción explícita
resuelve a FAST. En las filas HTTP de esta campaña se conserva la métrica publicada de cada ensayo.
La ventana exacta de medición de C8 no consta en el resumen de Qwen4.

| Medición | Código | JSON | Prosa |
| --- | ---: | ---: | ---: |
| Decodificación C1, MTP sin flags, `Q4_K` (tok/s) | 154,2 | 160,9 | 72,6 |
| Decodificación C1, DFlash2 con el pack objetivo `rot_lut4+6` (16,2 GiB), TURBO (tok/s) | 154,4 *(B8)* | 161,6 *(B8)* | 90,4 *(con #1455)* |
| C8 en servicio, `Q4_K_A8` (tok/s) | 237,2 | 238,5 | 189,1 |
| C8 en servicio, `rot_lut4+6` en TURBO (tok/s) | 233,4 | 227,0 | 190,4 |

Las mediciones C1 Edit fueron de 260,4 tok/s con `Q4_K_A8` y de 273,2 tok/s con `rot_lut4+6` en TURBO.

| Medición | Valor |
| --- | ---: |
| Prefill, un nodo, 32K / 64K / 128K (tok/s) | 3.324 / 3.034 / 2.824 *(TURBO en `83c6d0859b`; con el prefill MTP, #1455: 3.315 / 3.134 / 2.917; FAST 2.539 / 2.408 en 32K / 64K)* |
| Prefill, par USB4, 32K / 64K / 128K (tok/s) | 5.150 / 5.279 / 5.137 *(TURBO en `83c6d0859b`)* |
| Prefill, relación entre el par y un nodo en `83c6d0859b`, 32K / 64K / 128K | 1,55× / 1,74× / 1,82× |
| C8 en servicio con `rot_lut4+6`, tiempo de expulsiones de memoria del dispositivo (s) | 0,00 *(17,35 GiB de page cache liberados)* |
| Veredicto de la validación v2 de `rot_lut4+6` en TURBO | pendiente *(paridad greedy 256/256; sonda de filas con 0 bytes PASS)* |
| Paso MoE enrutado, 16 / 32 filas, `rot_lut4+6` frente a `Q4_K_A8` (ms) | 56,12 / 103,58 frente a 60,95 / 117,33 *(microbench; 0 bytes distintos)* |
| Router, dos réplicas, C16: agregado / TTFT p50 / TTFT p90 | 62,5 chunks/s / 0,006 s / 7,46 ms *(p90 −14,8 % frente a `incumbent`; 32/32 ok)* |
| Torre de visión en la GPU, codificación de una imagen (ms) | 0,54–1,51 *(torre HIP compartida, cos = 1,000000; imagen HTTP de Inkling de extremo a extremo 1.027 ms)* |

### Cambios de rendimiento y validación

Los cambios EXACT conservan los bits que indica la columna de evidencia. Las opciones numéricas de FAST
indican su validación frente a la ruta de referencia. Los controles booleanos de esta tabla se desactivan
con `=0`. Para restablecer el tope de ventana de DeepSeek, usa `STRIX_DS41_PREFILL_MOE_WINDOW_CAP=8192`.
Consulta los [controles por opción](toggles.es.md).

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

### Los demás modelos principales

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

Mediciones anteriores de la campaña con los ajustes FAST por defecto salvo indicación.
Las filas marcadas «e2e» incluyen el tiempo de respuesta completo.

| Modelo | Hardware | Decodificación C1 (tok/s) | C8 en servicio (tok/s) | Prefill 32K (tok/s) |
| --- | --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | Par USB4 | 77,7 *(Edit)* / 36,9 *(Prosa)* | 139,8 *(Edit)* / 146,1 *(Prosa)* | 1.269,1 *(caliente, 32,5K, antes de #1462)* |
| MiniMax M3.1 Flash | Par USB4 | 26,2 *(Edit)* / 20,1 *(Prosa)* | 98,8 *(Prosa)* / 71,8 *(Edit)* | 680,5 *(32,5K)* |
| GLM-5.3 Flash | Par USB4 | 36,2 *(Prosa)* | 72,9 *(Prosa e2e)* | 580,6 *(32,5K; 8K: 616)* |
| ERNIE 5.5 Flash Preview | Par USB4 | 17,98 *(sin flags, con #1456)* | 16,46 *(sin flags e2e, 8 slots)* | 120,1 *(rank 0 exacto, 32,5K)* |
| Hy4-flash | 1 nodo | 23,2 | 46,6 *(e2e, +20 % frente a exact)* | 688,7 *(32,5K)* |
| Nemotron 3.5 Bolt E4B (motor Gemma 4) | 1 nodo | 205,6 *(2K MTP)* / 73,9 *(8K)* | 250,1 *(`--streams 8`)* | 4.345,1 *(32,5K; 2K: 4.906,9)* |
| Inkling 2 Mini | 1 nodo | 51,7 | 240,1 *(FAST)* / 316,5 *(TURBO)* | 1.889,2 *(35K)* |

## Campaña del 2026-11-30

### Strix Halo (HIP)

Ryzen AI Max+ 395 con Radeon 8060S, 128 GB de memoria por nodo y límites de potencia de fábrica.
Los pares se conectaron por USB4. Cada sección indica su revisión de medición.

#### Decodificación HTTP con una petición

Medido en `697e0a9296`, 2026-11-30. FAST con sus ajustes por defecto. Una petición HTTP (C1), hasta 256
tokens de salida en modo voraz, tras el calentamiento. La tasa excluye el tiempo hasta el primer token
(TTFT). Cada triplete sigue el orden de los tamaños de prompt.

| Modelo | Hardware | Contenido | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.es.md) | Par USB4 | Código | DSpark | 1,796 / 6,348 / 21,249 | 60.2 / 54.4 / 59.1 | 24.6 / 24.6 / 24.6 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.es.md) | Par USB4 | Prosa | DSpark | 1,745 / 6,260 / 24,151 | 50.7 / 52.6 / 54.2 | 24.7 / 24.4 / 24.5 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.es.md) | Par USB4 | Chat | DSpark | 1,716 / 6,601 / 24,778 | 31.8 / 31.7† / 35.4 | 24.7 / 24.7† / 24.7 |
| [GLM-5.3 Flash](models/glm-5.3/README.es.md) | Par USB4 | Código | MTP | 1,695 / 6,062 / 19,829 | 42.6 / 38.5 / 39.3 | 25.9 / 25.5 / 25.2 |
| [GLM-5.3 Flash](models/glm-5.3/README.es.md) | Par USB4 | Prosa | MTP | 1,813 / 6,377 / 24,390 | 45.7 / 41.2 / 42.9 | 25.8 / 25.5 / 25.1 |
| [GLM-5.3 Flash](models/glm-5.3/README.es.md) | Par USB4 | Chat | MTP | 1,781 / 6,717 / 25,017 | 39.5 / 36.5 / 32.8 | 25.9 / 25.5 / 25.2 |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.es.md) | Par USB4 | Código | DSpark | 1,879 / 6,281 / 20,385 | 28.1 / 29.3 / 24.1 | 26.9 / 29.0 / — |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.es.md) | Par USB4 | Prosa | DSpark | 1,877 / 6,294 / 23,731 | 39.0 / 27.2 / 26.1 | 28.0 / 27.2 / — |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.es.md) | Par USB4 | Chat | DSpark | 1,852 / 6,635 / 24,360 | 27.7 / 23.2 / 22.3 | 25.6 / 23.3 / — |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | 1 nodo | Código | MTP | 1,879 / 6,486 / 21,153 | 34.8 / 55.8 / 45.9 | — / — / — |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | 1 nodo | Prosa | MTP | 1,951 / 6,631 / 25,155 | 42.2 / 51.6 / 39.6 | — / — / — |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | 1 nodo | Chat | MTP | 1,921 / 7,000 / 25,835 | 37.8 / 37.0 / 37.3 | — / — / — |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 nodo | Código | Auto | 2,074 / 7,974 / 27,121 | 38.5 / 39.7 / 37.0 | 36.9 / 35.5 / 32.2 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 nodo | Prosa | Auto | 2,030 / 7,180 / 27,498 | 43.1 / 42.8 / 40.5 | 36.9 / 35.6 / 32.1 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 nodo | Chat | Auto | 1,990 / 7,575 / 28,229 | 35.9 / 34.4 / 34.0 | 36.9 / 35.6 / 32.0 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Código | MTP | 1,998 / 7,036 / 23,454 | — / — / 65.4 | — / — / 35.5 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Prosa | MTP | 1,872 / 6,534 / 24,856 | 132.4 / 119.3 / 99.9 | 72.7 / 65.0 / 63.2 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Chat | MTP | 1,849 / 6,902 / 25,535 | 71.9† / 63.4 / 44.2† | 48.9† / 42.2 / 30.9† |

† DeepSeek chat de 6,601 tokens: 245 tokens de salida. Nemotron chat de 1,849 / 25,535 tokens: 228 / 245
tokens de salida. El código de 1,998 / 7,036 tokens terminó tras 120 / 12 tokens de salida. El brazo
plano usó `--draft off`.

#### Decodificación por CLI

Medido en `697e0a9296`, 2026-11-30. CLI en FAST con sus ajustes por defecto, una petición y hasta 256
tokens de salida. Hy4 usa BASE como referencia. Prompts de prosa.

| Modelo | Hardware | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | 1 nodo | MTP | 2,048 / 8,192 / 32,500 | 40.6 / 48.0 / — | 23.3 / 23.8 / 23.6 |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | 1 nodo | MTP | 2,048 / 8,192 / 32,500 | 51.2 / 39.0 / 39.0 | 14.2 / 13.9 / 13.1 |
| [Hy4-flash](models/hy4-flash/README.es.md) | 1 nodo | Draft | 2,048 / 8,192 / 32,500 | 24.9 / 25.3 / 26.8 | 17.0 / 17.0 / 16.9 |

Medido en `42fd3c3f7e`, 2026-11-30. CLI en FAST con sus ajustes por defecto, una petición y hasta 128
tokens de salida. Hy4 usa BASE como referencia.

| Modelo | Hardware | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | 1 nodo | MTP | 2,048 / 8,192 | 36.6 / 38.0 | 14.2 / 13.9 |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | Par USB4 | MTP | 2,048 / 8,192 | 43.8 / 42.1 | — |
| [Hy4-flash](models/hy4-flash/README.es.md) | 1 nodo | Draft | 2,048 / 8,192 | 23.9 / 24.1 | 17.0 / 17.0 |
| [Hy4-flash](models/hy4-flash/README.es.md) | Par USB4 | Draft | 2,048 / 8,192 | 31.1 / 28.6 | — |
| [GLM-5.3 Flash](models/glm-5.3/README.es.md) | Par USB4 | MTP | 2,048 / 8,192 | 40.0 / 34.6 | — |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.es.md) | Par USB4 | DSpark | 2,048 / 8,192 | 52.0 / 44.4 | — |

Escalado del par frente a un nodo con el draft por defecto, en el orden de los prompts. Qwen3.8-27B 1.20× / 1.11×. Hy4-flash 1.30× / 1.19×.

#### Prefill en Strix Halo

Medido en `42fd3c3f7e`, 2026-11-30. FAST con sus ajustes por defecto salvo donde figura TURBO. Los pares
medidos usaron transporte USB4 host-only en la configuración 2bq. Las filas CLI de 32,500 tokens proceden
de una sola ejecución. En HTTP se descartó el calentamiento.

| Modelo | Hardware | Ruta | Perfil | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 322.5 / 1,202.2 (variable) · 1,895.5 / 1,897.1 · 1,566.6 |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 707.2 / 646.5 / 557.7 |
| [Qwen3.8-27B](models/qwen3.8-27b/README.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 908.0 / 1,057.4 / 968.5 |
| [Hy4-flash](models/hy4-flash/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 822.3 / 782.3 / 735.5 |
| [Hy4-flash](models/hy4-flash/README.es.md) | Par USB4 | CLI (capas) | FAST | 2,048 / 8,192 / 32,500 | 818.0 / 1,354.1 / 1,326.3 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.es.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 785.7 / 1,681.7 / 1,522.3 |
| [GLM-5.3 Flash](models/glm-5.3/README.es.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 721.1 / 913.3 / 634.0 |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.es.md) | Par USB4 | CLI (TP2) | FAST | 2,048 / 8,192 / 32,500 | 319.0 / 720.1 / 720.7 |
| [ERNIE 5.5 Flash Preview](models/ernie-5.5-flash-preview/device-pair.md) | Par USB4 | CLI (capas) | FAST | 2,048 / 8,192 / 32,500 | 368.4 / 566.4 / 594.8 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 / 32,500 | 3,969.6 / 3,888.9 / 3,487.1 |
| [Ruta Gemma 4](models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | CLI | FAST | 2,048 / 8,192 | 5,068.3 / 4,950.7 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 nodo | HTTP | FAST | 2,280 / 9,116 / 35,170 | 1,859.6 / 2,251.9 / 1,920.9 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 nodo | HTTP | TURBO | 2,280 / 9,116 / 35,170 | 2,131.9 / 2,441.8 / 2,076.9 |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | 1 nodo | HTTP | FAST | 2,136 | 929.0 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.es.md) | Par USB4 | HTTP | FAST | 1,971 | 695.7 |
| [GLM-5.3 Flash](models/glm-5.3/README.es.md) | Par USB4 | HTTP | FAST | 2,037 | 698.0 |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.es.md) | Par USB4 | HTTP | FAST | 1,923 | 307.1 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | HTTP | FAST | 2,118 | 3,634.9 |

Escalado del par frente a un nodo, en el orden de los tamaños de prompt de la tabla. Qwen3.8-27B 1.28× / 1.64× / 1.74×. Hy4-flash 0.99× / 1.73× / 1.80×.

ERNIE usó prompts sintéticos de tokens repetidos.

La fila CLI de Qwen Flash muestra las repeticiones por longitud de prompt. A 2,048 tokens, la tasa varió
según el estado de la caché de páginas. Para el par se requiere una medición con el despliegue admitido.

#### Resultados HIP adicionales

Mediciones del 2026-11-30 con HIP en los nodos Strix Halo y con los límites de potencia de fábrica indicados arriba.
Las filas adicionales de HIP conservan sus revisiones de medición para documentar las pruebas históricas de dispositivo.
[Cargas y detalles de validación](performance.md#hip-results-from-2026-11-30).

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
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | 1 nodo | `--http-batch 8` | 31.8 | 45.7 | 62.1 | 75.7 | 59.9 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | 1 nodo | Plazas automáticas, contexto de 8,192 | 29.4 | 31.5 | 38.0 | 44.3 | 50.6 |
| [Nemotron 3.5 Bolt E4B](models/nemotron-3.5-bolt-e4b/README.es.md) | 1 nodo | Ruta por cohortes | 130.3 | 122.9 | 186.7 | 214.9 | 219.3 |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1/README.es.md) | Par USB4 | 8 plazas, contexto de 8,192 | 37.5 | 44.7 | 48.9 | 67.0 | 67.4 |
| [GLM-5.3 Flash](models/glm-5.3/README.es.md) | Par USB4 | Ruta por cohortes | 27.9 | 33.3 | 36.8 | 40.5 | 40.5 |
| [MiniMax M3.1 Flash](models/minimax-m3.1/README.es.md) | Par USB4 | 8 plazas | 20.4 | 29.4 | 41.8 | 57.6 | 58.3 |
| [ERNIE 5.5 Flash Preview](models/ernie-5.5-flash-preview/device-pair.md) | Par USB4 | 1 plaza, serializado | — | — | — | 16.7 | — |

### RTX PRO 6000 (CUDA)

#### Decodificación HTTP con una petición

Medido en `697e0a9296`, 2026-11-30. RTX PRO 6000, límite de potencia de 522 W. FAST con sus ajustes por
defecto, HTTP C1, una plaza, contexto máximo de 34,816 tokens y 256 tokens voraces por petición tras el
calentamiento. El decode excluye TTFT. Inkling usó el ejecutable compilado en `4598ff4edc`, con el mismo código
CUDA que `697e0a9296`. Qwen Flash usó el paquete de pesos GSQ-RCO-IQ3_S.

| Modelo | Contenido | Especulación | Prompt (tokens) | Por defecto (tok/s) | Plano (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | Código | Auto | 2,074 / 7,974 / 27,121 | 87.6 / 88.7 / 61.0 | 88.4 / 78.3 / 56.9 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | Prosa | Auto | 2,030 / 7,180 / 27,498 | 96.4 / 85.2 / 60.1 | 88.5 / 79.4 / 56.6 |
| [Inkling 2 Mini](models/inkling2-mini/README.md) | Chat | Auto | 1,990 / 7,575 / 28,229 | 90.7 / 80.7 / 58.9 | 88.6 / 78.8 / 55.8 |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | Código | MTP | 1,879 / 6,486 / 21,153 | 134.1 / 127.9 / 130.2 | 90.9 / 93.5 / 94.7 |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | Prosa | MTP | 1,951 / 6,631 / 25,155 | 147.4 / 155.1 / 142.9 | 99.4 / 104.0 / 85.4 |
| [Qwen3.8-Flash-Next](models/qwen3.8/README.es.md) | Chat | MTP | 1,921 / 7,000 / 25,835 | 138.9 / 128.7 / 121.4 | 92.0 / 88.3 / 80.3 |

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

## Evaluación de perfiles en Strix Halo, 2026-11-25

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
[metodología](methodology.es.md).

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

Para la cualificación específica de cada ruta, consulta el
[servicio en cohorte](engine/scheduling/multi-request-cohort.md#shared-serving-decoder) y la
[precisión de KV](architecture/07-state-kv-and-recurrence.md#shared-kv-and-tier-policy).
