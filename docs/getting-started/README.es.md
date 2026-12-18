# Primeros pasos: requisitos, compilación y ejecución

[English](README.md) · [Español](README.es.md) · [README principal](../../README.es.md)

Elige el modelo y el backend en el [catálogo](../models/README.md) y comprueba
la ruta en la [matriz de soporte](../support-matrix.md). Instala un
[paquete publicado](../install.es.md) para tu plataforma o compila el código fuente.
La [referencia del lanzador](strix-cli.md) explica cómo inspeccionar el modelo,
planificar la colocación y revisar el comando. La [referencia del motor](engine-reference.md)
recoge los argumentos nativos y las opciones de CMake.

<a id="what-you-need"></a>

## Qué se necesita

Estas son configuraciones de ejemplo. Para Qwen4 en un nodo, consulta los
[pesos Q4_K y el sidecar](../models/qwen4-35b-a3b.md#prepare-a-q4_k-target).
Para los demás modelos, consulta los requisitos de su guía.

| Requisito | Qwen3.8-Flash-Next | DeepSeek V4.1 Flash |
|---|---|---|
| **Máquinas** | un Strix Halo (`gfx1151`) con **128 GB** | dos Strix Halo con 128 GB cada uno, dos cables USB4 directos, la [serie de parches del driver USB4](https://github.com/hyukudan/strix-halo-usb4-driver); opcionalmente un PC con CUDA y una RTX PRO 6000 |
| **SO / pila de GPU** | Linux, ROCm/HIP (probado con ROCm core 10.1 en `/opt/rocm/core-10.1`) | igual; CUDA para las partes RTX opcionales |
| **Ficheros del modelo** | GGUF UD-Q4_K_XL (~111 GB) + sidecar MTP Q8_0 | el GGUF de expertos de 2 bits, la superposición densa de 6.5 bits, los paquetes trellis y el drafter DSpark ([docs/models/deepseek-v4.1/production-defaults.md](../models/deepseek-v4.1/production-defaults.md#production-identity-environment-of-both-ranks)) |
| **Herramientas de compilación** | CMake >= 3.24, Ninja, un compilador C++20, cabeceras de desarrollo de OpenSSL si se activa SHA-256 acelerado | igual |

MiniMax necesita su directorio EXL3 de 3.06 bpw admitido y assets de draft locales compatibles para DSpark;
GLM necesita su directorio EXL3 de 4.05 bpw y los assets MTP nativos. Ambos usan dos ranks Linux Strix Halo
con el driver USB4 y la biblioteca trellis. La RTX independiente necesita Windows WDDM, CUDA, el modelo
Q2/Q8 admitido y los assets de recibo/estado/referencia. Los manifiestos de modelos, la procedencia de las conversiones y los avisos
obligatorios se enumeran en [modelos y procedencia](../reproduce.md#models-and-provenance).

La configuración del kernel/IOMMU corresponde al propietario de la máquina. Mantenga traducidos los controladores USB4; nunca desactive
el IOMMU para ganar velocidad. Registre el kernel en ejecución y `amdgpu.iommu_perfopt` en los recibos de tiempos y compare
PerfOpt activado/desactivado solo con el mismo kernel.

Las herramientas de línea de comandos reciben IDs de token; los servidores HTTP incorporan los tokenizadores y las plantillas de chat propios de los modelos.

<a id="build"></a>

## Compilación

Los comandos asumen Linux y `gfx1151`. Ajusta `ROCM_PREFIX` a tu instalación de HIP.
La ruta del ejemplo es la utilizada con ROCm 10.1. Instala el paquete de desarrollo de
OpenSSL para `STRIX_USE_OPENSSL_SHA256=ON` o usa `OFF` para el hash incluido.

Los generadores de una sola configuración (como Ninja) usan `Release` si
`CMAKE_BUILD_TYPE` está vacío o no se indica, también en la compilación CUDA independiente.
Se conserva cualquier tipo explícito. Los generadores multiconfiguración mantienen
su selección de configuración (`--config Release`).

```sh
ROCM_PREFIX=/opt/rocm/core-10.1
export PATH="$ROCM_PREFIX/bin:$PATH"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER="$ROCM_PREFIX/bin/amdclang++" \
  -DSTRIX_ENABLE_HIP_RUNTIME=ON \
  -DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON \
  -DSTRIX_BUILD_EXPERIMENTAL_Q4K_A8_PROBE=ON \
  -DSTRIX_USE_OPENSSL_SHA256=ON \
  -DBUILD_TESTING=ON
ninja -C build strix-tokenize strix-hip-decode-token strix-serve
ninja -C build strix-deepseek41-rank strix-deepseek41-serve   # DeepSeek (family module, STRIX_FAMILY_DEEPSEEK41=ON by default)
```

MiniMax y GLM también necesitan las cabeceras y el archivo de trellis adoptados. Tras la configuración HIP común,
use un checkout relativo `TRELLIS` que contenga `include/strix_trellis.h` y
`build-qualification-v03/libstrix_trellis.a`:

```sh
cmake -S . -B build -DSTRIX_FAMILY_MINIMAX=ON -DSTRIX_MINIMAX_TRELLIS_DIR=TRELLIS
ninja -C build strix-minimax-rank strix-minimax-serve
cmake -S . -B build -DSTRIX_FAMILY_GLM5=ON -DSTRIX_GLM5_TRELLIS_DIR=TRELLIS
ninja -C build strix-glm5-rank
```

Los ajustes de API/biblioteca trellis de producción de DeepSeek y las instrucciones completas de compilación por motor están en
[Compilar cada motor](../reproduce.md#build-each-engine). Configure y compile ambos ranks de forma idéntica.
Los objetivos de las familias MiniMax y GLM requieren estas opciones de compilación aunque sus valores predeterminados de ejecución sean rápidos.

Las partes CUDA para la RTX PRO se compilan por separado con `-DSTRIX_ENABLE_CUDA_DS41=ON`. `ctest --test-dir build` ejecuta
las pruebas de host y de dispositivo (muchas pruebas de dispositivo necesitan la GPU y los ficheros del modelo). Todas las opciones de CMake se enumeran en
[docs/getting-started/engine-reference.md](engine-reference.md#build-options).

<a id="prepare-token-ids"></a>

## Preparar IDs de tokens

Guarda el prompt en `prompt.txt` y usa el mismo GGUF que usarás para generar.
El tokenizador emite comas y la opción `--prompt-ids` de Qwen lee IDs separados
por espacios. Si instalaste un paquete, usa su ejecutable `strix-tokenize`.

```sh
./build/strix-tokenize MODEL.gguf plain prompt.txt | tr ',' ' ' > prompt.ids
```

Para calibrar HTTP usa el mismo comando con `calibration.txt` y guarda
`calibration.ids`. El arranque con MTP automático requiere al menos 17 IDs
(`wc -w < calibration.ids`). Añade texto representativo si faltan IDs.

<a id="run"></a>

## Ejecución

Empiece con el comando simple del motor seleccionado: las optimizaciones de producción están activadas por defecto
cuando se superan sus protecciones de modelo, forma, recursos y referencia, y `--print-effective-config` (RTX
independiente: `--print-config`) muestra la configuración resuelta antes de cualquier trabajo en el dispositivo
([valores predeterminados e interruptores de desactivación](../methodology.es.md#defaults-and-off-switches)). El
[contrato de perfiles](../toggles.es.md#perfiles-y-admisión-automática) explica cuándo se aplica
el valor del manifiesto y cuándo decide el ejecutable nativo. Cada guía detalla los assets y las opciones.

- [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md): convierte el paquete Q4_K, ejecuta la
  [CLI](../models/qwen4-35b-a3b.md#generate-from-the-cli) o
  [inicia HTTP](../models/qwen4-35b-a3b.md#start-http) con el sidecar 1207.

- [Qwen3.8-Flash-Next](../models/qwen3.8/README.es.md#qwen-recommended-command): un nodo; `--profile`,
  [contexto largo y YaRN](../models/qwen3.8/README.es.md#qwen-long-context), caché de prefijo, servidor HTTP.
- [Par DeepSeek V4.1 Flash](../models/deepseek-v4.1/README.es.md#deepseek-pair) y
  [RTX independiente](../models/deepseek-v4.1/README.es.md#deepseek-standalone-rtx); RTX + par:
  [etapas del pipeline](../models/deepseek-v4.1/pipeline-stages.md).
- [Par MiniMax M3.1 Flash](../models/minimax-m3.1/README.es.md#minimax-pair).
- [Par GLM-5.3 Flash](../models/glm-5.3/README.es.md#glm-pair) y [GLM en una RTX PRO 6000](../../src/cuda/models/glm/README.md).
- [Nemotron 3.5 Bolt E4B](../models/nemotron-3.5-bolt-e4b/README.es.md#compilación-y-ejecución) (compilación opcional).
- [Inkling 2 Mini](../models/inkling2-mini/README.md) y [ERNIE 5.5 Flash Preview](../models/ernie-5.5-flash-preview/device-pair.md): guías de generación y HTTP.
- [Hy4-flash](../models/hy4-flash/README.es.md#modos-de-servicio): HTTP experimental en un nodo, un par por capas o TP2 con HIP.
- Exposición de los servidores, autenticación y límites: [servicio](../serving.es.md#exposición-de-los-servidores).
