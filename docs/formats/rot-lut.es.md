# Formato de pesos rot-lut (`rot-lut4-g32-v1`, `rot-lut6-g32-v1`)

[English](rot-lut.md) · [Español](rot-lut.es.md)

rot-lut es el formato de pesos de pocos bits propio del motor para productos de matrices en RDNA 3.5 (`gfx1151`,
Strix Halo). Guarda una matriz a 4 o 6 bits por peso. Los pesos se rotan, se asignan a una tabla de niveles no
uniforme propia de cada matriz y se escalan cada 32 pesos en pasos de cuarto de octava. Cada pack queda ligado al
checkpoint del que se codificó.

| Elemento | Estado |
| --- | --- |
| Contrato del formato, referencia de host, codificador calibrado | Implementado, pasan los tests de host |
| Herramienta de packs `strix-rot-lut-pack-build` | Implementada |
| Lanzador y kernels HIP (`rows_valu`, `tile_iu8`, `tile_f16`) | Implementados, paridad bit a bit con la referencia de host en `gfx1151` |
| Bench de dispositivo `strix-hip-rot-lut-pack-bench` | Implementado, sin modelo |
| Enlace con un motor (cargador, fila de perfil, valor por defecto) | **Sin enlazar.** Ningún motor, perfil ni valor por defecto carga todavía un pack rot-lut |
| Calidad del modelo (gate v2) y tok/s de extremo a extremo | **Pendientes.** No se ha medido ninguno. No se reclama ningún tier |

El formato, las herramientas y los kernels ya sirven para construir, inspeccionar y cronometrar packs. Un modelo no
se ejecuta con ellos hasta que su ruta enlace el cargador y el pack pase la compuerta de calidad que indica su resumen.

- [Qué es y por qué existe](#qué-es-y-por-qué-existe)
- [Cómo se guarda un peso](#cómo-se-guarda-un-peso)
- [Cómo evalúa el dispositivo una matriz](#cómo-evalúa-el-dispositivo-una-matriz)
- [Cómo elige el codificador los bytes](#cómo-elige-el-codificador-los-bytes)
- [Ficheros de pack y vínculo con el checkpoint](#ficheros-de-pack-y-vínculo-con-el-checkpoint)
- [Dónde usar cada ancho](#dónde-usar-cada-ancho)
- [Paso a paso: construir, inspeccionar y cronometrar un pack](#paso-a-paso-construir-inspeccionar-y-cronometrar-un-pack)
- [Resultados medidos](#resultados-medidos)
- [Trabajo pendiente](#trabajo-pendiente)
- [Mapa de fuentes](#mapa-de-fuentes)

## Qué es y por qué existe

En Strix Halo, el decode lee una vez por token todos los pesos de las capas activas. Los bytes leídos fijan la
velocidad, así que el formato busca reducirlos al mínimo. También necesita aritmética entera exacta, para que
cualquier número de filas dé los mismos bits. rot-lut combina cinco piezas:

1. **Rotación (Walsh–Hadamard de 256).** Cada bloque de 256 entradas se multiplica por una matriz ortogonal fija
   `R = (1/16) H256 D`. `H256` es la matriz de Hadamard de Sylvester y `D` una diagonal de signos fija. Las filas
   guardadas son `W' = W Rᵀ`, y el consumidor rota su entrada una vez: `y = W x = W' (R x)`. La rotación reparte un
   peso o una entrada grande por todo su bloque de 256, así que hacen falta menos bits para cubrir el resto del
   rango. Es la base `iu4r-h256-v1` de [`src/core/iu4r.hpp`](../../src/core/iu4r.hpp).
2. **Tabla de niveles no uniforme por matriz (LUT).** Un código es un signo y un índice a una tabla de 8 (4 bits) o
   32 (6 bits) magnitudes int8 en `[1, 127]`, estrictamente crecientes y sin nivel cero. El codificador ajusta una
   tabla por matriz a la forma de la distribución de sus pesos. Con niveles uniformes se gastarían códigos en las
   colas, donde hay pocos pesos.
3. **Micro-tiers de cuarto de octava.** Cada grupo de 32 pesos lleva un tier `t` de 4 bits y se escala por `2^(-t/4)`,
   de 1 a `2^-3.75`. Entre un tier y el siguiente hay un paso de un 16 %. Así cada grupo ajusta la tabla a su propio
   rango por 4 bits cada 32 pesos (0,125 bits por peso).
4. **Una escala FP32 por fila de salida.** Con `iso-var` también se pueden corregir las escalas de fila de la cabeza
   para devolver a la salida de cada fila la varianza que la cuantización le quita. Sin esa corrección, la
   dispersión de los logits se estrecha ([corrección de varianza](#corrección-de-varianza-iso-var)).
5. **Vínculo con el checkpoint.** Un pack registra el SHA-256 del checkpoint y, para cada matriz, un digest de origen,
   uno de calibración y uno de payload. El cargador rechaza un pack codificado desde otros bytes
   ([ficheros de pack](#ficheros-de-pack-y-vínculo-con-el-checkpoint)).

El valor de un peso guardado es

```text
weight(row, j) = s_row * 2^(-t_g / 4) * level(code_j)
level(code)    = (sign ? -1 : +1) * table[index],   code = sign << (Bits - 1) | index
```

## Cómo se guarda un peso

Una fila son `K / 256` tiles. Un tile es el trabajo de una wave de 32 lanes, y cada campo está alineado a 4 bytes. A
esta disposición se le llama "wave-striped".

| Ancho | Bytes por tile | Contenido del tile | Bits por peso (tiles) | Con la escala de fila, K = 2048 | K = 512 |
| --- | ---: | --- | ---: | ---: | ---: |
| `rot-lut4-g32-v1` | 132 | 32 palabras de ocho códigos de 4 bits y una palabra con ocho tiers | 4,125 | 4,141 | 4,188 |
| `rot-lut6-g32-v1` | 196 | el plano bajo de 4 bits como arriba, 32 medias palabras con los 2 bits altos y la palabra de tiers | 6,125 | 6,141 | 6,188 |

- La palabra `l` del plano bajo guarda los elementos `8l .. 8l+7`, con el elemento `j` en el nibble `j % 8`.
- El nibble `g` de la palabra de tiers es el tier de los elementos `32g .. 32g+31`.
- Cabecera por tensor (`8 + 2^(Bits-1)` bytes): versión `1`, bits, log2 del grupo de tier `5`, flags `0`, log2 del
  tile `8`, tres bytes a cero y la tabla int8.
- `K` (el ancho de entrada) tiene que ser un múltiplo positivo de 256. Las matrices con cualquier otro ancho no se
  pueden codificar.

## Cómo evalúa el dispositivo una matriz

Hay dos identidades numéricas.

**Identidad entera (decode, M = 1 .. 65.535 filas).** La entrada rotada se codifica como valores con signo de 8 bits,
con una escala FP32 por bloque de 256. Para cada fila de salida y cada fila de entrada:

```text
d_g      = suma sobre los 32 elementos del grupo g de level * a8          (int32, exacta)
tile_sum = fma(tier(t_7), d_7, ... fma(tier(t_0), d_0, +0) ...)           (FP32, g ascendente)
acc      = fma(tile_sum, s_row * act_scale, acc)                          (FP32, tiles ascendentes)
```

Los productos enteros son exactos y los dos pasos FP32 tienen un orden fijo. Cualquier planificación que respete ese
orden da los mismos bits, así que la planificación por lanes y la tensorial son iguales bit a bit.

**Identidad FP16 (prefill y lotes anchos del drafter).** Los pesos se expanden con una tabla FP16 de 256 entradas,
`fp16(level * 2^(-t/4))`, y se multiplican por entradas FP16 con el paso tensorial FP16. El contrato no fija el orden
de la acumulación FP32 dentro de la instrucción tensorial. Por eso esta identidad se comprueba contra una referencia
en double con margen `(K + 4) * 2^-24` sobre la suma absoluta, no bit a bit. Es una identidad distinta de la entera.

| Planificación | Filas (M) | Camino de hardware | Identidad |
| --- | --- | --- | --- |
| `rows_valu` | 1 .. 4 | Una wave por salida, productos enteros empaquetados de 4 bytes (cualquier dispositivo wave32) | Entera |
| `tile_iu8` (`tile_iu8_multi`) | cualquiera, por defecto desde M = 4 | Paso tensorial con signo de 8 bits 16×16×16; un workgroup cubre 64 salidas × hasta 64 filas de entrada y decodifica cada peso una sola vez para todas ellas | Entera (igual bit a bit a `rows_valu`) |
| `tile_f16` | cualquiera | Paso tensorial FP16 | FP16 (con margen) |

`tile_iu8` y `tile_f16` necesitan las instrucciones tensoriales y la disposición de fragmentos de RDNA 3 / RDNA 3.5.
En otros dispositivos sus lanzadores se niegan con `hipErrorNotSupported` en lugar de calcular otra cosa. Con el
valor por defecto del lanzador (`kLaneScheduleRows = 3`), el camino entero usa `rows_valu` hasta 3 filas y `tile_iu8`
desde 4. Los dos dan los mismos bits.

**Decodificación sin tabla en memoria.** Un codebook de 16 entradas cabe en cuatro registros. Los códigos se
convierten en bytes de nivel con la instrucción de permutación de bytes de AMD (`v_perm_b32`). Una palabra de ocho
pesos de 4 bits se decodifica en once operaciones enteras, sin lecturas de memoria y sin paso de signo. Los códigos
de 6 bits usan dos codebooks y una máscara de bytes. La regla de la permutación está escrita para el host en
`byte_select_model`, en la cabecera del formato. El test de paridad del dispositivo comprueba la instrucción contra
ella antes de comparar ningún resultado de kernel.

## Cómo elige el codificador los bytes

El codificador corre en el host y lee directamente los valores de origen (BF16, Q8_0, otros formatos que decodifica
el lector de origen de packs, o un experto de un banco GGUF). Nunca lee una copia cuantizada intermedia. Tiene dos
modos:

- **Simple** (sin `--moments`): minimiza el error cuadrático de los pesos en la base rotada.
- **Calibrado** (`--moments`): minimiza el error de salida `(w - q)ᵀ H (w - q)`, donde `H = Σ x xᵀ` es el segundo
  momento (una aproximación del hessiano) de las entradas que de verdad alimentan la matriz, rotado igual que los
  pesos.

Cada matriz pasa por estos pasos ([`host_rot_lut_calib.hpp`](../../include/strix/weight/host_rot_lut_calib.hpp)):

1. **Ajuste de la tabla.** El codificador parte de una rejilla Lloyd-Max gaussiana generalizada con la curtosis de los
   pesos normalizados por grupo. Después afina los niveles por mínimos cuadrados sobre hasta 512 filas de muestra,
   ponderadas por las energías de entrada si hay momentos.
2. **Escala inicial.** Prueba nueve escalas de fila, desde `pico / nivel máximo` hasta media octava por debajo. Una
   escala menor recorta el pico pero estrecha la rejilla de todos los grupos.
3. **Codificación con realimentación del error** (calibrado). Los códigos se eligen en `K` ascendente, y el error de
   redondeo de cada entrada se propaga a las que faltan por codificar a través del factor inverso verificado de `H`
   amortiguada. El factor se comprueba: `max |Uᵀ U H − I| < 1e-5`, o la construcción se detiene. `rtn_guard` garantiza
   que el resultado no es peor que la codificación simple al nivel más cercano.
4. **Reajuste y descenso.** Un reajuste en forma cerrada de la escala de fila y un reajuste conjunto del tier y los
   códigos de cada grupo se alternan con barridos de descenso por coordenadas (`--sweeps`, 3 por defecto). Un paso
   solo se acepta si baja el error de salida.
5. **`frozen_guard`** (activo por defecto). Cada fila ejecuta también, desde el mismo punto de partida, el reajuste
   que conserva sus códigos. La fila se queda con el camino que termina más bajo, así que nunca acaba por encima de
   ninguno de los dos. Esto duplica el coste de reajuste y descenso de cada fila.

El codificador da los mismos bytes con cualquier número de hilos y cualquier juego de instrucciones del host. Sus
sumas nunca usan multiply-add fusionado y todas las reducciones mantienen un orden fijo. El test
`strix-rot-lut-calib-fma-hash` compara un build con FMA disponible contra el build base.

### Corrección de varianza (`iso-var`)

La cuantización quita algo de energía a cada fila. En la cabeza de vocabulario eso estrecha la distribución de los
logits. `iso-var=ALPHA` multiplica cada escala de fila por `(wᵀ H w / qᵀ H q)^(ALPHA/2)`, acotado a `[0.98, 1.12]`. Así
una fila con energías mal estimadas solo mueve su logit un factor acotado. Sin momentos, `H = I`. `ALPHA` está en
`[0, 1]`, y 0 deja las escalas sin cambiar.

### Expertos enrutados (`cone=`)

Un experto que se enruta poco ve pocas filas de calibración. `cone=POOLED[:TAU]` acerca los momentos propios de ese
experto a los momentos agregados de su banco: `H_e = n/(n+τ) H̃_e + τ/(n+τ) H̃_pool + damp·I`. El `τ` por defecto es
512 filas para `K ≥ 2048` y 128 por debajo. Un experto que nunca se enrutó se codifica contra el agregado.

### Factores compartidos (`FactorCache`)

El factor inverso solo depende de los momentos y de `--damp`. Las matrices que leen la misma entrada comparten un
factor: por ejemplo q, k y v de una capa, o gate y up. El factor se construye en la primera de esas matrices y se
libera tras la última. `--no-factor-cache` construye un factor por matriz y da los mismos bytes en el pack.

## Ficheros de pack y vínculo con el checkpoint

`strix-rot-lut-pack-build` escribe el contenedor compartido de packs de pocos bits en su versión verificada,
`strix-lowbit-pack/v3` ([`rot_lut_pack.hpp`](../../include/strix/weight/rot_lut_pack.hpp)):

- **Vínculo con el checkpoint.** El pack registra el SHA-256 en bruto del checkpoint del que se codificó. Al abrir el
  pack con `--weights` se calcula el hash del checkpoint y se rechaza si no coincide.
- **Digests por entrada.** Cada matriz lleva un digest de origen (los bytes desde los que se codificó), uno de
  calibración (el fichero de estadísticas, el nombre de la entrada y las opciones del codificador) y uno de payload.
  El fichero tiene además un digest completo.
- **Identidad de contenido.** Es un único hash sobre todo lo anterior. Los recibos citan la etiqueta corta, y un
  enlace fija la identidad completa.
- **Identidad del pack.** `rot-lut4-g32-v1` (todas las entradas de 4 bits), `rot-lut6-g32-v1` (todas de 6 bits) o
  `rot-lut4+6-g32-v1` (los dos anchos), seguida de `@` y los 16 primeros dígitos hexadecimales de la identidad de
  contenido.
- **`first_gate`.** Indica la compuerta de calidad que hay que pasar primero: `fast` si el pack solo tiene entradas
  de 6 bits y `turbo` si tiene alguna de 4 bits.
- **Alineación.** Cada payload empieza en un desplazamiento múltiplo de 4096 bytes, así que los planos quedan
  alineados a palabra al mapear el fichero.

El pack es un sidecar. Solo contiene las matrices que nombra su plan, y el checkpoint sigue aportando todo lo demás
(embeddings, normas, routers, etc.). Los ejemplos usan el sufijo `.rotlut-pack`; las herramientas no exigen ningún
sufijo. El cargador que ya usan los motores (`LowbitPack::open`) rechaza los packs rot-lut, así que un pack solo se usa
donde un enlace pide el cargador rot-lut.

## Dónde usar cada ancho

### Bytes por peso frente a tipos de bloque GGUF habituales

La tabla solo compara el coste de almacenamiento. **No** se ha medido la calidad de rot-lut frente a estos tipos (ver
[trabajo pendiente](#trabajo-pendiente)).

| Almacenamiento | Bytes por 256 pesos | Bits por peso |
| --- | ---: | ---: |
| `rot-lut4-g32-v1` (K = 2048, con la escala de fila) | 132 + parte de fila | 4,141 |
| GGUF `Q4_K` | 144 | 4,500 |
| GGUF `Q5_K` | 176 | 5,500 |
| `rot-lut6-g32-v1` (K = 2048, con la escala de fila) | 196 + parte de fila | 6,141 |
| GGUF `Q6_K` | 210 | 6,5625 |
| GGUF `Q8_0` | 272 | 8,500 |
| BF16 | 512 | 16 |

Los checkpoints GGUF mixtos suben los tensores sensibles a tipos más anchos, así que su media de bits por peso
queda por encima de la de su tipo base.

### Guía de colocación

Es una guía para escribir planes, no un valor por defecto cualificado. Cada colocación necesita su propia compuerta.

**Modelos de hasta unos 100B de pesos** (Qwen4-35B-A3B, Inkling 2, Nemotron, Hy4, ERNIE): todo el modelo en
rot-lut4+6.

- 4 bits: expertos enrutados y cabeza de vocabulario (la cabeza con `iso-var`).
- 6 bits: proyecciones densas, atención, expertos compartidos y cualquier matriz que el plan marque como sensible.

**MoE grandes de 300B a 500B de pesos** (DeepSeek V4.1, GLM-5.3, MiniMax M3.1): híbrido propuesto.

- Los expertos enrutados se quedan en el formato trellis EXL3 (atribución del formato: exllamav3) a unos 3 bits por
  peso, a través del [códec trellis](../engine/kernels/trellis-codec.md) compartido.
- La cabeza de vocabulario, las matrices densas y de atención y los drafters van en un pack sidecar rot-lut.
- Aritmética de memoria, no una medida: cada 100B de pesos de expertos ocupan unos 14 GB menos a 3,0 bits que a los
  4,14 bits de rot-lut4 (`1e11 × 1,14 / 8` bytes), o unos 55 GB para 385B de pesos de expertos. Las escalas por fila y
  por columna del formato trellis añaden un poco a su lado.
- Ninguna ruta enlaza todavía esta combinación.

**Drafters (DFlash2, MTP):** usa `rot-lut4-g32`. Con verificación exacta, el target comprueba cada token propuesto,
así que los tokens de salida son los del propio target sea cual sea la precisión del drafter. La precisión del
drafter solo puede cambiar la tasa de aceptación y, con ella, la velocidad. La tasa de aceptación de los drafters
rot-lut aún no se ha medido. Las matrices empaquetadas ocupan 4,14 bits por peso en lugar de 16, 3,9 veces menos.

### Qué debe dejar fuera un plan

- Tensores que no son productos de matrices: embeddings de tokens (`embed_tokens`, `token_embd`, que son búsquedas
  de filas), normas, biases, los routers que quieras mantener exactos y los tensores `candidate_selector.*` de DFlash.
- Matrices cuyo ancho de entrada `K` no es múltiplo de 256. La herramienta las rechaza antes de calcular ningún hash o
  escribir nada.

Los tensores que no se listan siguen sin cambios en el checkpoint.

## Paso a paso: construir, inspeccionar y cronometrar un pack

Los comandos usan marcadores relativos: `MODEL.gguf` (o un safetensors, un directorio o su índice), `PLAN.txt` y
`OUT.rotlut-pack`.

### 0. Compilar las herramientas

```sh
cmake --build build --target strix-rot-lut-pack-build          # host, cualquier SO
cmake --build build --target strix-hip-rot-lut-pack-bench      # build HIP, gfx1151
```

### Construcción en un solo comando (`--auto`)

```sh
strix-rot-lut-pack-build --weights MODEL.gguf --auto 4+6 [--family generic|hy4|inkling2-mini|ernie|qwen]     [--out PACK] [--print-plan PLAN.txt] [--dflash DRAFTER.safetensors [--dflash-bits 4|6] [--dflash-out PACK]]
```

`--auto` genera el plan con un mapa de nombres de tensores (`strix/weight/rot_lut_auto_plan.hpp`) y construye
el pack en la misma ejecución. `4+6` codifica los bancos de expertos enrutados a 4 bits y las proyecciones
densas y la cabeza de vocabulario a 6 bits (`rot-lut4+6-g32-v1`); `6` o `4` codifican toda matriz a ese ancho.
`--family` elige el mapa de nombres de la familia; `generic` (por defecto) clasifica los nombres habituales de
GGUF y safetensors. Una matriz que el codificador no admite se lista como omitida con su motivo. Sin `--out` el
pack se escribe como `<raíz del checkpoint>.rotlut-pack` junto al checkpoint, el primer nombre que busca el
descubrimiento de packs hermanos (`STRIX_ROT_LUT_PACK=auto`). `--dflash` codifica también el checkpoint del
borrador por bloques en su propio pack, para `--dflash-rot-lut`. Sin `--moments` la codificación es simple.
Con `--moments FIT.bin --heldout GATE.manifest` se usa la primera entrada cuyo consumidor coincide
con la matriz, incluidos los expertos `BANK#EXPERT`. Si el archivo contiene las estadísticas
agrupadas del banco, se activa `cone=`. La proyección de bajada usa su propia diagonal.
Las matrices sin coincidencia conservan la codificación simple y se informa de su número.
Si ninguna coincide, la construcción falla. El plan aún requiere validación.

`--auto s2` (alias `s2+6`) usa 6 bits para las matrices densas, los expertos compartidos y la
cabeza. Para los expertos enrutados usa 325 en w2 y en las dos primeras y seis últimas capas
de w1/w3, y 275 en las capas intermedias de w1/w3.
`325+6` y `275+6` codifican los bancos de
expertos enrutados como [entradas de pares H64](../engine/rot-lut325.md#pack-entries) a 3,25 o 2,75 bits por peso y
mantienen las proyecciones densas y la cabeza a 6 bits; un plan puede mezclar ambas anchuras de pares línea a línea.

### 1. Escribir el plan

Cada línea nombra una matriz:

```text
TENSOR BITS ROLE [INPUT|-] [iso-var=ALPHA] [cone=POOLED[:TAU]]
```

| Campo | Significado |
| --- | --- |
| `TENSOR` | Nombre del tensor en el checkpoint. En un banco GGUF de expertos de rango 3, `BANK#EXPERT` elige un experto (decimal, sin ceros a la izquierda; un nombre exacto tiene prioridad). |
| `BITS` | `4` o `6`. |
| `ROLE` | Una etiqueta de `[a-z0-9_.@-]`, de 64 caracteres como máximo (`dense`, `head`, `expert-gate`, ...). Se guarda con la entrada. |
| `INPUT` | El nombre de la entrada en un fichero `--moments`, para la codificación calibrada. `-` o nada da la codificación simple. |
| `iso-var=ALPHA` | Corrección de varianza de las escalas de fila, `ALPHA` en `[0, 1]`. Úsala en la cabeza de vocabulario. |
| `cone=POOLED[:TAU]` | Acerca los momentos de un experto enrutado a los momentos agregados `POOLED` de su banco. Necesita `INPUT`. |

`#` empieza un comentario, al principio de la línea o tras un espacio. Un tensor repetido o un plan vacío se rechazan.

```text
# PLAN.txt: rot-lut4+6, codificación simple
output.weight              4 head    -  iso-var=0.5
blk.0.attn_qkv.weight      6 dense
blk.0.attn_output.weight   6 dense
blk.0.ffn_gate_shexp.weight 6 shared
blk.0.ffn_gate_exps.weight#0 4 expert-gate
blk.0.ffn_gate_exps.weight#1 4 expert-gate
```

Un bucle de shell escribe las líneas de expertos de un banco:

```sh
for e in $(seq 0 255); do echo "blk.0.ffn_up_exps.weight#$e 4 expert-up"; done >> PLAN.txt
```

`iso-var` sin momentos usa `H = I`. El `0.5` de arriba es solo un ejemplo. Usa el valor que elija tu compuerta.

### 2a. Construir un pack simple

```sh
strix-rot-lut-pack-build --weights MODEL.gguf --plan PLAN.txt --out OUT.rotlut-pack \
    --threads 32 --report OUT.tsv
```

La herramienta primero resuelve y comprueba cada matriz del plan (nombre, forma, `K % 256`), después calcula el hash
del checkpoint y por último codifica. No sobrescribe un `--out` ni un `--report` que ya existan. Imprime una línea
JSON por matriz y otra final para el pack. Las líneas de cada matriz incluyen `identity`, `bits_per_weight`,
`payload_bytes`, la `table` ajustada y `relative_weight_error` (`Σ|q−w|² / Σ|w|²` en la base rotada). La línea del
pack es la misma que la de [inspección](#3-inspeccionar-y-verificar).

`--threads N` (por defecto, los hilos del hardware) es el trabajo de una matriz. `--jobs N` (por defecto, `--threads`)
codifica a la vez hasta N matrices simples (sin `INPUT`) de como máximo 16 Mi pesos, un hilo cada una: un checkpoint
con muchas matrices pequeñas, como las entradas `BANK#EXPERT` de los bancos enrutados, mantiene ocupados todos los
hilos en lugar de arrancar un equipo de hilos por matriz. Una matriz mayor espera a esas y se codifica sola con
`--threads`. Las entradas, las líneas JSON y las filas del informe conservan el orden del plan, y los bytes del pack
son los mismos para cualquier valor de `--threads` y `--jobs`. `--jobs 1` codifica una matriz cada vez.

### 2b. Construir un pack calibrado

1. Captura las entradas de las matrices del plan y escribe ficheros de momentos de disposición completa
   (`strix-calib-moments/v4`, con `strix-calib-moments-from-rows --layout full`; ver
   [packs calibrados de pocos bits](../engine/lowbit-calibration.md)).
2. Escribe un manifiesto held-out con todas las ventanas de la compuerta con la que vas a juzgar el pack. Cada línea
   es `NAME TOKEN_COUNT IDS_PATH`.

```sh
strix-rot-lut-pack-build --weights MODEL.gguf --plan PLAN.txt --out OUT.rotlut-pack \
    --moments fit.moments --heldout GATE_MANIFEST.txt \
    --damp 0.005 --sweeps 3 --threads 32 --report OUT.tsv
```

- `--moments` exige al menos un `--heldout`. Se rechazan las estadísticas cuyas ventanas, o cualquier tramo de 32 ids
  de token, coincidan con una ventana held-out. Así el pack se puede juzgar limpiamente con esa compuerta.
- Cada línea del plan con `INPUT` necesita esa entrada en uno de los ficheros `--moments`, con un ancho igual a la `K`
  de la matriz y disposición completa.
- Si hay varios ficheros `--moments`, se leen de uno en uno, en el orden dado.
- Las líneas calibradas imprimen además `relative_output_error`, `factor_identity_error`, `damp` y `factor_reused`.
  Los parámetros de cono e `iso-var` se imprimen cuando se usan.
- Opciones: `--damp D` fija la amortiguación relativa a la diagonal media (0,005 por defecto). `--sweeps N` fija los
  barridos de descenso. `--no-feedback` desactiva la realimentación del error. `--no-refit` desactiva los reajustes.
  `--no-factor-cache` desactiva el factor compartido y deja los bytes igual.

### 3. Inspeccionar y verificar

```sh
strix-rot-lut-pack-build --inspect OUT.rotlut-pack --weights MODEL.gguf
```

Con `--weights`, la herramienta comprueba que el pack está ligado a este checkpoint. También comprueba el contenedor,
cada digest de payload, la identidad de contenido y el enlace de cada entrada, e imprime:

```json
{"pack":"OUT.rotlut-pack","identity":"rot-lut4+6-g32-v1","tag":"rot-lut4+6-g32-v1@<16 hex>",
 "content_identity":"<64 hex>","checkpoint":"<64 hex>","checkpoint_verified":true,"first_gate":"turbo",
 "lut4_entries":...,"lut6_entries":...,"weights":...,"payload_bytes":...,"bits_per_weight":...}
```

Sin `--weights` sigue comprobando el pack, pero imprime `"checkpoint_verified":false`.

### 4. Cualificar y cronometrar en el dispositivo

Ejecuta primero el fixture del dispositivo. Escribe un pack aleatorio de cuatro matrices, con los dos anchos y
`K = 256 / 512 / 2048`, y lo cualifica:

```sh
strix-hip-rot-lut-pack-bench --synthetic ./rot-lut-synthetic     # el directorio no debe existir
```

Después ejecuta el pack real:

```sh
strix-hip-rot-lut-pack-bench --pack OUT.rotlut-pack --weights MODEL.gguf \
    --tensor output.weight --tensor blk.0.attn_qkv.weight --iterations 30
```

Para cada matriz, el bench comprueba las primeras `--check-rows` salidas (512 por defecto) y las 16 últimas:

- Los packs de entrada A8 y FP16 del dispositivo son iguales bit a bit a los del host.
- `rows_valu` con M = 1 .. 4 es igual bit a bit a la referencia de host.
- `tile_iu8` con M = 96 es igual a la referencia, e igual a sí mismo con M = 1, 2, 3, 4, 5, 16, 17, 33, 48, 64 y 65.
- `tile_f16` con M = 96 queda dentro del margen FP16.

Después cronometra la matriz completa: `rows_valu` con M = 1, 3 y 4, `tile_iu8` con M de 4 a 128 y `tile_f16` con M
de 16 a 128. Cada caso es un lanzamiento descartado seguido de `--iterations` lanzamientos sincronizados, y el bench
da el mejor y la mediana. La salida `0` significa que pasaron todas las comprobaciones, `1` que falló alguna y `77`
que no hay dispositivo HIP. El bench no ejecuta ningún modelo, así que anota el dispositivo, el estado de energía, el
kernel y `amdgpu.iommu_perfopt` con cualquier tiempo que cites.

### 5. Pasar la compuerta antes de usarlo

Un pack es una propuesta numérica hasta que pasa la compuerta del modelo. Cuando una ruta lo enlace, ejecuta
[gate v2](../methodology.es.md) en el tier que indica `first_gate`, contra el camino exacto del mismo motor y sobre
las ventanas del manifiesto held-out.

## Resultados medidos

Todos los resultados son de una AMD Radeon 8060S (`gfx1151`, 120 W Performance). Son **solo construcciones de packs
y benchmarks de kernels sin modelo**:

- No se ha ejecutado ningún modelo con estos packs, y no se reclama ninguna cifra de tok/s ni de calidad de un modelo.
- El kernel en ejecución y el ajuste `amdgpu.iommu_perfopt` no se anotaron con estos tiempos. Anótalos cuando se
  repitan estas ejecuciones.
- Los tok/s de extremo a extremo y la calidad gate v2 frente a BF16 están pendientes de ejecuciones limpias cuando se
  integre el enlace con el motor.

### Packs construidos

| Pack | Matrices | Pesos | Identidad | Bits por peso | Fichero del pack | Error relativo de los pesos |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Qwen4-35B-A3B, modelo completo | 30.971 | 34,13B | `rot-lut4+6-g32-v1` | 4,2377 | 17,0 GiB | aprox. 0,67 % (cabeza y expertos de 4 bits), aprox. 0,047 % (densas y compartidos de 6 bits) |
| Drafter DFlash2 de Qwen4-35B-A3B | 46 | — | `rot-lut4-g32-v1` | 4,1372 | 132 MiB | — |
| Drafter DFlash2 de Inkling 2 Mini | 46 | — | `rot-lut4-g32-v1` | 4,1357 | 194 MiB | — |
| Inkling 2 Mini, densas y cabeza | 420 | — | `rot-lut6-g32-v1` (`first_gate: fast`) | 6,1408 | 721 MiB | 0,047 % |
| Drafter MTP de Inkling 2 Mini | 30 | — | — | — | 158 MiB | — |
| Drafter MTP de Nemotron | 23 | — | — | — | 5,8 MiB | — |

Notas sobre esta tabla:

- El error relativo de los pesos es `Σ|q−w|² / Σ|w|²` por matriz, tomado de las líneas JSON de la herramienta.
- El tamaño del fichero incluye el índice del contenedor y la alineación a 4096 bytes de cada entrada. El payload de
  Qwen4 por sí solo es `34,13e9 × 4,2377 / 8` ≈ 18,1 GB (16,8 GiB).
- Los ficheros BF16 de los drafters ocupan unos 535 MB (DFlash2 de Qwen4) y 945 MB (DFlash2 de Inkling 2 Mini). Esos
  ficheros contienen también tensores que los packs dejan fuera (embeddings, tablas del selector). Para las matrices
  empaquetadas en sí, la relación es `16 / 4,14` ≈ 3,9.

### Tiempos de kernel

Las matrices salen del pack completo de Qwen4-35B-A3B. Cada valor es un lanzamiento sobre la matriz entera, medido en
30 lanzamientos cronometrados. El ancho de banda es el número de bytes del payload de la matriz dividido por el
tiempo.

`rows_valu` y `tile_iu8` pasaron la paridad bit a bit con la referencia de host en todas las comprobaciones, y
`tile_f16` quedó dentro de su margen FP16.

`output.weight`: 248.320 × 2.048, `rot-lut4-g32`, 263,2 MB.

| M (filas de entrada) | Planificación | Identidad | Tiempo (ms) | GB/s |
| ---: | --- | --- | ---: | ---: |
| 1 | `rows_valu` | Entera | 1,272 | 206,9 |
| 4 | `tile_iu8` | Entera | 1,448 | 181,8 |
| 16 | `tile_iu8` | Entera | 1,491 | 176,5 |
| 32 | `tile_iu8` | Entera | 2,369 | 111,1 |
| 64 | `tile_iu8` | Entera | 4,454 | 59,1 |
| 64 | `tile_f16` | FP16 | 2,794 | 94,2 |

Con M = 4, `tile_iu8` es 1,50× más rápido que `rows_valu` con M = 4 en esta matriz. Por eso el camino entero pasa a la
planificación tensorial a partir de 4 filas.

`blk.0.attn_qkv.weight`: 8.192 × 2.048, `rot-lut6-g32`, 12,9 MB.

| M (filas de entrada) | Planificación | Identidad | Tiempo (ms) | GB/s |
| ---: | --- | --- | ---: | ---: |
| 1 | `rows_valu` | Entera | 0,0492 | 261,7 |
| 16 | `tile_iu8` | Entera | 0,0769 | 167,4 |
| 64 | `tile_iu8` | Entera | 0,1925 | 66,9 |
| 64 | `tile_f16` | FP16 | 0,1298 | 99,2 |

De 1 a 16 filas, el tiempo de la matriz grande de la cabeza solo sube un 17 %: los pesos se leen una vez para todas
las filas. Con 64 filas `tile_f16` es más rápido que `tile_iu8`. Como es otra identidad, una ruta solo puede elegirlo
donde su propia compuerta lo permita (prefill, lotes anchos del drafter).

## Trabajo pendiente

- Enlazar el cargador en la ruta de un motor y registrar con qué tier se ejecuta.
- Gate v2 de cada pack en su tier `first_gate`, contra el camino exacto y sobre ventanas held-out.
- Medir la tasa de aceptación de los drafters con packs rot-lut.
- Tok/s de extremo a extremo en un nodo en reposo, anotando el kernel y `amdgpu.iommu_perfopt`.
- Cronometrar `strix-rot-lut-pack-build` sobre un checkpoint real con `frozen_guard` activado y desactivado.
- Añadir el bench al censo de scratch de kernels (`tools/kernel_scratch_targets.txt`) para que la CI compruebe el
  scratch y los spills de estos kernels.

## Mapa de fuentes

| Pieza | Fichero |
| --- | --- |
| Contrato del formato, almacenamiento, referencia de host | [`include/strix/weight/formats/rot_lut_g32.hpp`](../../include/strix/weight/formats/rot_lut_g32.hpp) |
| Plan de tiles de la planificación tensorial | [`include/strix/weight/formats/rot_lut_tile_plan.hpp`](../../include/strix/weight/formats/rot_lut_tile_plan.hpp) |
| Base de rotación `iu4r-h256-v1` | [`src/core/iu4r.hpp`](../../src/core/iu4r.hpp) |
| Codificador calibrado | [`include/strix/weight/host_rot_lut_calib.hpp`](../../include/strix/weight/host_rot_lut_calib.hpp) |
| Entradas del pack, identidad, cargador | [`include/strix/weight/rot_lut_pack.hpp`](../../include/strix/weight/rot_lut_pack.hpp) |
| Origen de matrices del checkpoint, `BANK#EXPERT` | [`include/strix/weight/pack_source.hpp`](../../include/strix/weight/pack_source.hpp) |
| Kernels HIP | [`src/core/lowprec_hip/rot_lut4_g32_kernels.hpp`](../../src/core/lowprec_hip/rot_lut4_g32_kernels.hpp) |
| Lanzador HIP | [`include/strix/hip_rot_lut_launcher.hpp`](../../include/strix/hip_rot_lut_launcher.hpp) |
| Herramienta de packs | [`tools/rot_lut_pack_build.cpp`](../../tools/rot_lut_pack_build.cpp) |
| Bench de dispositivo | [`tools/bench/hip_rot_lut_pack_bench.hip`](../../tools/bench/hip_rot_lut_pack_bench.hip) |
| Estadísticas de calibración y procedencia | [packs calibrados de pocos bits](../engine/lowbit-calibration.md) |
