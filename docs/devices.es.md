# Dispositivos: declarar una tarjeta conocida o un clúster en una línea

[English](devices.md)

Cada binario de GPU enlaza su tarjeta mediante la declaración de dispositivos (`strix-devices-v1`, ver
[deployment.es.md](deployment.es.md)). Una entrada puede nombrar un **modelo de dispositivo conocido**; cada ruta se
dimensiona entonces a ese modelo: cuánta memoria planifica, qué pesos quedan en VRAM, cuáles van a memoria fijada del
host o se leen del fichero del modelo, cuántas posiciones y huecos de sesión caben, y el mínimo que necesita cuando
nada cabe.

## Una línea

En la línea de órdenes de cualquier ruta:

```
--device-profile rtx-5090-32
```

(o `STRIX_DEVICE_PROFILE=rtx-5090-32`). En el fichero de declaración:

```toml
schema = "strix-devices-v1"

[devices.main]
uuid = "GPU-..."              # la identidad de la tarjeta, como antes
profile = "rtx-5090-32"       # el fabricante sale del perfil
roles = ["replica"]

[devices.host]
kind = "cpu"
memory_gib = 64               # RAM del host que las rutas pueden planificar (opcional)
```

Cualquier valor del perfil se puede sustituir en la entrada: `memory_gib = 30` (un presupuesto menor),
`bandwidth_gbytes_ps`, `units`. `profile = "custom"` toma todos los valores de la entrada (`memory_gib` obligatorio).

El núcleo residente HIP ofrece la aritmética FP16 con escala por grupo como selección explícita. El barrido FP32
es la opción predeterminada. La declaración solo selecciona el esquema de ejecución para la forma FP16.

Una entrada GPU puede declarar también los puntos de cambio de las rutas residentes de proyección de bajo bit
(q4_g64 / q6_g64) medidos en ese dispositivo: `lowbit_rows = { small_rows = 64, wide_panels = 64 }` (los valores
medidos en un Strix Halo, gfx1151 con 40 CU, con el fixture sin modelo `strix-hip-dense-lowbit-bench`). Los
lanzamientos de como mucho `small_rows` filas usan entonces el esquema small-M, y los lanzamientos small-M de al menos
`wide_panels` paneles de 64 columnas procesan de 17 a 32 filas como un solo bloque de 32 filas. Los dos esquemas con
escala por grupo calculan los mismos bits. El perfil `strix-halo-128` aporta estos puntos a los lanzamientos
q4_g64 / q6_g64 con escala por grupo en un dispositivo gfx1151. La entrada explícita `lowbit_rows` tiene prioridad.
En ausencia de ambos, la forma con escala por grupo usa el bloque de 128 filas en todos los lanzamientos.

Un **clúster de tarjetas iguales** es una entrada sin identidad:

```toml
[devices.pair]
profile = "rtx-5090-32"
count = 2
interconnect = "pcie5x16"     # pcie5x16, pcie4x16, pcie4x4, oculink4x4, usb4, 1gbe ... 100gbe
roles = ["replica"]
```

Esa entrada es *planificada*: el planificador la dimensiona y predice su velocidad de decodificación; la puerta nunca
la enlaza (cada tarjeta en la que corre un proceso se sigue declarando con su propia identidad). Ninguna tarjeta del
catálogo tiene NVLink, así que `nvlink` se rechaza.

## Qué presupuesto gana

Un único resolvedor (`include/strix/device/budget.hpp`) sirve a todas las rutas, igual a la CLI que al servidor:

1. las opciones propias de la ruta (`--vram-total-gib`, `--ram-total-gib` y sus variables de entorno), `none` = sin límite;
2. el `memory_gib` de la entrada (host: el `memory_gib` de la unidad cpu);
3. la memoria del perfil;
4. nada: la ruta usa lo que la tarjeta tiene libre, como sin perfil.

Seleccionar un perfil con `--device-profile` o `STRIX_DEVICE_PROFILE` conserva el límite explícito de `memory_gib`.
Al arrancar se rechaza un límite explícito superior al total visible. De un presupuesto menor se descuenta
la memoria ya ocupada. Si falta la lectura de memoria libre, su valor sigue siendo desconocido. La línea de
recibo del dispositivo y `/api/status` muestran `profile=` y el presupuesto solo cuando se declara uno.

| Ruta | Qué dimensiona el presupuesto |
|---|---|
| DeepSeek V4.1 Flash, RTX independiente | los límites de dispositivo completo del planificador de niveles: arena en VRAM, nivel fijado en host, el resto del fichero |
| GLM-5.3 Flash, productor RTX | los mismos límites (`--device-profile` en el productor) |
| Qwen, servidor RTX | los pesos quedan en VRAM: rechaza antes de cargar si no caben; huecos de sesión según el presupuesto |
| Rutas HIP planificadas con `--deploy-check` (DeepSeek serve, MiniMax, Gemma 4) | los datos del dispositivo que lee el plan de despliegue |

## Catálogo

Especificaciones públicas del fabricante salvo los campos que lista la columna `measured`. Los picos son TFLOPS / TOPS
densos (FP16 y FP8 a la tasa de acumulación FP16; las GeForce ejecutan BF16 a la mitad); 0 = sin camino tensorial o no
declarado. La memoria de las tarjetas NVIDIA es el total que informa el runtime. La compilación incorpora
los perfiles de [data/devices/profiles.toml](../data/devices/profiles.toml). El comando `strix-device-plan --toml`
exporta esos perfiles con las clases de interconexión.

Las entradas con `unmeasured = true` dejan sin definir el ancho de banda, las tasas de cómputo y los ajustes de
planificación. Pueden aportar una capacidad de memoria por defecto con `memory_source = "specified"`. Entre las
entradas genéricas de capacidad desconocida están Strix Halo de 32 CU, Gorgon (`gfx1152`, `gfx1153`), AMD CDNA
(`gfx942`, `gfx950`), Intel Arc Xe2, Apple Silicon y el perfil HIP genérico. Completa en la declaración del
dispositivo los datos que falten para dimensionar la carga. Una entrada del catálogo por sí sola no garantiza
compatibilidad con modelos ni con kernels.

| perfil | arch | memoria GiB | GB/s | unidades | FP32 | FP16 | BF16 | FP8 | FP4 | INT8 | enlace host | medido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| rtx-pro-6000-blackwell-96 | sm_120 | 95.59 | 1792 | 188 SM | 125.0 | 500.0 | 500.0 | 1000.0 | 2000.0 | 1000.0 | pcie5x16 | memory_bytes, units |
| rtx-5090-32 | sm_120 | 31.84 | 1792 | 170 SM | 104.8 | 419.0 | 209.5 | 838.0 | 1676.0 | 838.0 | pcie5x16 | - |
| rtx-5080-16 | sm_120 | 15.92 | 960 | 84 SM | 56.3 | 225.1 | 112.6 | 450.2 | 900.5 | 450.2 | pcie5x16 | - |
| rtx-4090-24 | sm_89 | 23.99 | 1008 | 128 SM | 82.6 | 330.3 | 165.2 | 660.6 | 0 | 660.6 | pcie4x16 | - |
| strix-halo-128 | gfx1151 | 117.19 | 243 | 40 CU | 29.7 | 59.4 | 59.4 | 0 | 0 | 59.4 | integrated | memory_bytes, memory_gbytes_ps, units |
| dgx-spark-gb10-128 | sm_121 | 128.00 | 273 | 48 SM | 0 | 125.0 | 125.0 | 250.0 | 500.0 | 250.0 | nvlink-c2c | - |
| rx-9070-xt-16 | gfx1201 | 16.00 | 640 | 64 CU | 48.7 | 195.0 | 195.0 | 389.0 | 0 | 389.0 | pcie5x16 | - |
| gorgon-halo-192 | - | 192,00 (especificada) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | integrated | - |

La RTX 5090 tiene la generación de SM y la velocidad de memoria de la RTX PRO 6000 con 170 de sus 188 SM: las fases
limitadas por cómputo van un 10 % más lentas que en la PRO a igual memoria; la decodificación limitada por memoria, a
igual residencia, queda cerca.

### Añadir o ajustar un perfil y planificar pares desiguales

Cada perfil es una entrada `[[profiles]]` en [data/devices/profiles.toml](../data/devices/profiles.toml). La
compilación incorpora el catálogo. En una entrada con `unmeasured = true`, fija `memory_bytes` y
`memory_source = "specified"` si el fabricante indica la capacidad. Usa cero bytes si se desconoce. Para una
capacidad observada, incluye `memory_bytes` en `measured`. Si también fijas `memory_source`, usa `"measured"`
para esa observación.

Para planificar, `gorgon-halo-192` usa por defecto 192 GiB de memoria unificada total. El ancho de banda y el
número de CU siguen sin medirse y figuran como cero. El identificador de arquitectura del runtime está por
confirmar, así que `arch` está vacío y el perfil se selecciona por nombre.
Una declaración sin identidad aporta el tipo de memoria y la arquitectura conocida solo para planificar.
Para vincular una GPU hacen falta una identidad y un rol. Si se observan 176 GiB visibles, ese es el límite
del perfil. Con un tope explícito de 160 GiB y 20 GiB ocupados quedan 140 GiB antes de las reservas. La
memoria disponible del host y la GPU limitan por separado las asignaciones sobre el mismo respaldo físico.

El prefill automático en UMA mantiene el límite de 120 GiB del host para Strix Halo y comprueba la GTT
por separado. Aumentar el límite declarado requiere lecturas compatibles del host, del runtime y de la GTT.
La ejecución nativa sigue exigiendo una arquitectura cualificada con el tamaño de onda correspondiente.

Para ajustar un rango durante la ejecución, selecciona su perfil y fija `memory_gib`, `bandwidth_gbytes_ps` o
`units` en su entrada de la declaración de dispositivos o de la topología. Un `memory_gib` explícito tiene
prioridad sobre el perfil. Úsalo para declarar el presupuesto visible para la GPU si difiere de la memoria
unificada total. La línea de configuración efectiva muestra la memoria resuelta y su origen en la topología.
Mide el ancho de banda sostenido de lectura secuencial en el dispositivo antes de introducirlo como
`bandwidth_gbytes_ps` en la declaración o `memory_gbytes_ps` en el catálogo.

El [planificador de reparto por rangos](../include/strix/plan/rank_split.hpp) usa la memoria de cada rango para
admitir pesos residentes, bytes de KV y huecos de servicio. Entre los cortes que caben en memoria, elige el que
mejor equilibra el cuello de botella previsto de ancho de banda. Para predecirlo necesita el ancho de banda de
ambos rangos. Un par Strix Halo 128 y Gorgon Halo 192 puede usar las dos capacidades por defecto. Strix Halo
aporta 117,19 GiB de memoria observada visible para la GPU, y el rango de 192 GiB tiene más espacio para el
estado KV y los pesos residentes. Si los anchos de banda son iguales o faltan datos, conserva el corte anterior
cuando cabe en memoria. Si ambos valores se conocen y difieren, el planificador puede asignar más capas al rango
más rápido dentro de los límites de memoria.

## Datos de plan medidos

Un plan medido en un dispositivo entra por la declaración, nunca por el binario. Sin entrada, el lanzador mantiene su
plan incumbente. Los bits son los mismos en los dos casos; solo cambia el orden. El lanzamiento R1 por filas
(`moe_core/microscaled_r1.hpp`) lee una tabla por carga medida. Todas las claves son obligatorias, así que una entrada
nunca cubre una carga que no se midió:

```toml
[r1_rows_tiles.gfx1151-inkling-bank]
arch = "gfx1151"                          # como lo informa el runtime, sin sufijo de features
multiprocessors = 20                      # como lo informa el runtime (HIP cuenta WGP: 20, no 40)
experts = 128
hidden = 2304
intermediate = 1152
top_k = 8
formats = ["nvfp4", "mxfp8"]
cache_mib = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] # presupuesto por número de filas de 0 a 16; 0 conserva el orden anterior
```

Este ejemplo conserva el orden anterior. Fija un presupuesto mayor que cero solo tras verificar la medición para
el dispositivo y la carga correspondientes. Para revertir, quita la tabla.

Un lanzamiento de filas R1 puede abarcar hasta 16 filas enrutadas. Los lotes siguen usando trozos de hasta
8 filas por defecto. Quien llama puede habilitar trozos mayores indicando cuántas filas caben en el espacio
temporal de activación. El fixture sin modelo (`tests/moe_core/microscaled_r1_hip.hip`) mide las filas 4 y 8 con rutas uniformes,
sesgadas y con colisiones. Para las filas de 9 a 16 compara un lanzamiento con los trozos por defecto y
con un lanzamiento sin tesela, con rutas uniformes en todo el rango y también con rutas sesgadas y con
colisiones en las filas 12 y 16.

Dos tablas que cubren el mismo dispositivo, el mismo banco y algún formato común hacen que se rechace la declaración,
así que el orden de las entradas nunca decide un presupuesto. Las tablas pertenecen al dispositivo que enlaza un
arranque: se publican para ese dispositivo del runtime solo cuando el backend ya lo tiene, así que un arranque rechazado
no publica nada y un arranque en otro dispositivo no las cambia. Un arranque posterior en el mismo dispositivo publica
las tablas de su propia declaración; uno sin declaración las borra y el siguiente lanzamiento de ese dispositivo toma
el orden incumbente.

## Planificar sin GPU

`strix-device-plan` imprime el presupuesto y el plan de memoria de un perfil o de una declaración, a partir del
fichero de necesidades de una ruta (`strix-route-needs-v1`):

```
strix-device-plan --list
strix-device-plan --profile rtx-5090-32 --needs scripts/bench/rtx/needs/qwen-serve.toml
strix-device-plan --devices scripts/bench/rtx/devices/2x-rtx-5090.toml --needs scripts/bench/rtx/needs/qwen-serve.toml
```

Salida 0 = cabe, 3 = rechazado (la línea dice el mínimo). Para formas `count = N` añade una predicción por modelo de
ancho de banda (cada tarjeta lee su parte de los bytes por token al ancho de banda del perfil por la eficiencia medida
de la ruta, los bytes desbordados cruzan el enlace con el host, más N-1 saltos por la interconexión). Es una
predicción: ninguna forma está medida.

Servidor Qwen (pesos residentes, necesidades medidas): la RTX PRO 6000 admite 3 huecos a 34.816 posiciones; necesita
al menos 91,24 GiB, así que una RTX 5090 o 5080 rechaza, y también 2x RTX 5090 (46,62 GiB por tarjeta con un reparto
de capas a partes iguales).

## Emular una tarjeta menor

En una tarjeta grande, `--device-profile rtx-5090-32` hace que una ruta planifique para 31,84 GiB. El kit
[scripts/bench/rtx/devprof-emulate.sh](../scripts/bench/rtx/devprof-emulate.sh) ejecuta una orden de ruta por perfil en
una tarjeta fijada por UUID y guarda las líneas de presupuesto, plan y resultado de cada ejecución. Medido con las
opciones equivalentes de dispositivo completo en una RTX PRO 6000 (24 GiB de VRAM + 32 GiB de RAM): DeepSeek V4.1 Flash
independiente 6,55 tok/s (6,75 con DSpark), decodificación de GLM-5.3 Flash 0,67 tok/s en caliente; con ese
presupuesto la mayoría de expertos se leen del disco ([discrete-gpu.es.md](discrete-gpu.es.md)).
