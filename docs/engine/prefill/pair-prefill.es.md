# Prellenado en pareja y continuación en el rango 0

El traspaso en pareja es explícito: establezca `STRIX_QWEN_PF_PIPE=1` y
`STRIX_QWEN_PF_PIPE_DECODE=1` y, a continuación, lance un proceso por rango con
`--rank 0|1`. El transporte predeterminado es `usb4gpu` con el router por
tamaño; `--transport usb4auto` (o `usb4-auto`) restaura host. Los gates nativos
bit a bit/TTFT del seam directo están pendientes; las mediciones siguientes
usaron host. Véase la [decisión de transporte](../../coord/transport-routing.md). Utilice binarios, recursos del modelo,
identificadores de la petición, opciones numéricas y capacidad idénticos. El
fragmento predeterminado de la pareja es de 4,096 filas cuando se admite. Guardar
la sesión después de un prellenado en dos nodos requiere una longitud de petición
que sea múltiplo del tamaño del fragmento. Medido en dos nodos por USB4 (comprobación de la versión fusionada, un par nuevo por ejecución): tokens,
logits completos y estado final iguales a la ejecución en un nodo a 32K, 128K y con un prompt impar de
32,771 tokens. Prefill 32K **12.1-12.3 s (~2,660-2,710 tok/s)** frente a 19.2 s en un nodo; 128K
**46.5-46.9 s (~2,800 tok/s)** frente a 79.8 s.

El resolvedor ejecuta las peticiones cortas íntegramente en el rango 0, sin costura
ni traspaso. Antes, ambos rangos abren el enlace e intercambian un registro de admisión
con el prefijo, el protocolo y un estado (`pair_rank_startup`); un rechazo en
cualquiera de los dos detiene ambos rangos con el motivo. El traspaso MTP del prompt recorta esa
ruta a su plan en mosaicos y vota una vez más en el mismo enlace admitido (`pair_handoff_vote`): ambos
rangos toman el mismo prefijo final (un 0 acordado significa ambos en solitario) o ambos fallan con el
motivo del rango que rechaza, antes de cualquier hilo de canal o saludo de mosaico fijo. En otro caso, canaliza un prefijo legal, restaura la ejecución del
modelo completo en el rango 0 y consume el sufijo antes de la generación. Los
prefijos simples requieren mosaicos completos o una cola de al menos 16 filas que
sea múltiplo de ocho. MTP respeta además su escalera real de propietarios; su
continuación utiliza la frontera existente del predictor y de la sesión. El rango 1
termina tras su trabajo. Un conjunto cargado de costes por capa y de transferencia
compara las estimaciones en serie y en canalización, incluido el traspaso. Sin él,
el cruce provisional es de 28,672 filas: el ajuste disponible de ahorros de extremo
a extremo en 32K/128K cruza en 24,907, redondeado hacia arriba sobre la rejilla
medida de 4,096 filas. Vuelva a medir este umbral con fragmentos de 4,096 filas y el
nuevo traspaso; es una estimación, no una afirmación de velocidad para contextos
cortos.

El empaquetado de la costura protege con una barrera la instantánea D2D antes de
que flujos independientes puedan reutilizar las arenas de origen. Los archivos de
diagnóstico utilizan una copia propia de los bytes de preparación autenticados. La
versión 2 del protocolo de estado final utiliza dos ranuras fijadas de 16 MiB, un
flujo de copia separado, CRC32C por pieza y una única confirmación ACK tras todas
las instalaciones H2D. Ambos rangos deben utilizar esta versión del protocolo. El
coste de memoria es de 32 MiB de memoria del host fijada por cada traspaso activo.

## Piezas de costura en un solo sentido por la ruta de dispositivo

Con `usb4gpu`, una pieza de más de 64 KiB solo admite transferencia en un sentido si
el comunicador selecciona una ruta exclusivamente de dispositivo y el backend la soporta
(`dist::Communicator::transfer`). El emisor no publica recepción ni el receptor transmisión.
Una recepción anticipada existente se retira una vez mediante un intercambio simétrico de
relleno; las siguientes piezas en un sentido no anticipan otra recepción. La GPU receptora comprueba la
identidad y la suma de palabras de la trama igual que en un intercambio simétrico, y la
operación del emisor solo termina contra la recepción que publicó su par.

El CRC-32C de costura de esas piezas se calcula en el dispositivo en ambos extremos
(`xport::DeviceCrc32c`: un resumen por tramo de 64 KiB, combinados en el host), así que el
preparador del emisor no copia la pieza al host ni el del receptor la vuelve a leer.
Esto no excluye copias de host en la ruta alternativa del transporte. El valor es el CRC-32C
de host de los mismos bytes, bit a bit; el flujo de control (CRC por pieza, CRC de la trama
completa, ACK de consumo) no cambia; la igualdad nativa de logits sigue pendiente. Las piezas de 64 KiB o menos y
el transporte solo de host conservan el camino de host.

`transfer()` va en un solo sentido en todas las rutas del comunicador: en una ruta de host el
emisor envía y el receptor recibe y comprueba el trailer; en una ruta mixta la cabeza por host
y la cola por dispositivo van cada una en un solo sentido a la vez. La tabla de rutas
predeterminada envía por la ruta de host los tamaños desde 1 MiB hasta la capacidad de host del
comunicador, y la capacidad de host de este enlace es una pieza completa de 16 MiB: con la
tabla predeterminada cada pieza completa usa por tanto la ruta de host, las piezas de más de
64 KiB y hasta 1 MiB usan los anillos del dispositivo, y la ruta mixta solo sirve tamaños por
encima de la capacidad (ninguno en este enlace). `STRIX_DIST_ROUTE` (el mismo valor en ambos
rangos) selecciona otra tabla, por ejemplo `gpu` para comparar la ruta de dispositivo. No viaja carga de
relleno en el sentido no usado ni se publica una recepción anticipada. Solo un motor de
dispositivo sin forma en un sentido la rechaza, y la pieza usa entonces el intercambio
simétrico alternativo. Seleccionar `usb4gpu` no demuestra una transferencia sin copias (la
parte mixta se prepara en host); hay que consultar la tabla de rutas y los contadores reales
de transferencias en un sentido y de bytes.

`STRIX_PAIR_LINK_ONE_WAY=0` recupera el intercambio simétrico (una carga de relleno de tamaño
completo en el sentido no usado). Los rangos acuerdan el modo antes de cualquier pieza
(`agree_wire_mode`, o `agree_link` en una sesión sin descriptor de protocolo): unidireccional
solo cuando ambos lo permiten, así que un `=0` en un solo rango hace simétricos a los dos.
Si cualquiera de los rangos fija `STRIX_PAIR_LINK_DEVICE_CRC=0`, ambos calculan el CRC
de las piezas enrutadas en el host.

En una ruta de host unidireccional con CRC de host y sin segunda comprobación del emisor,
el comunicador copia la instantánea del dispositivo una sola vez a memoria bloqueada.
Usa el mismo CRC32C para el prefijo de la pieza y el campo final del transporte. El receptor
sigue comprobando los bytes recibidos. La segunda comprobación del emisor, las rutas mixtas
y los intercambios simétricos conservan la preparación por separado. El enlace de host
`usb4auto` envía directamente desde el búfer del pipe.

La ejecución imprime una línea
`qwen-pair link:`. `pieces`, `one-way` y `device-tx-bytes` / `device-rx-bytes` cuentan las
operaciones propias del intercambio de dispositivo. Los campos `host-route-*`, `gpu-route-*` y
`mix-route-*` cuentan cada pieza enrutada por el camino que su tamaño tomó en la tabla de rutas
(`strix/pair/piece_routes.hpp`). La ruta de host puede llevar todo el tráfico aunque el
enlace de dispositivo esté abierto. La línea `transport routes:` del arranque indica la
tabla y la ruta de una pieza completa.

El enlace es compartido (`pair::DeviceLink`, `src/xport/pair_device_link.hpp`). La pareja de
Gemma 4 también lo usa: su transporte predeterminado sigue siendo `usb4auto` (camino de host,
sin cambios) y `--transport usb4gpu` usa las mismas reglas de admisión, alternativa y CRC
en dispositivo (su línea de recibo es `g4-pair link:`).

Ambos controles están ON por defecto en el código; la cualificación nativa está pendiente.
Las pruebas de combinación CRC en CPU y preparación con vectores no ejecutan `DeviceCrc32c`,
`Communicator::transfer` ni colas GPU. Se requieren comparaciones nativas de CRC, ambos
sentidos, varios bloques, reutilización de ranuras, transiciones desde recepción anticipada,
rutas de host/mixtas, CRC OFF independiente y cierre tras fallos, con contadores reales de
ruta/bytes e igualdad completa de tokens, logits y estado para la carga de trabajo.
Compilar los kernels no demuestra esos requisitos.

## Equilibrio de etapas, copias de la costura y línea temporal de la pareja

`STRIX_PAIR_TIMING=1` imprime una línea `pair-timing` por fragmento y rango y una suma por
rango (el `strix::dist::PipelineTimeline` compartido): duración del fragmento, espera para
adquirir la costura, barrera del productor, empaquetado/carga de la costura y, en el hilo de
progreso, espera de D2H, CRC, cable, espera de ACK, espera de cabecera y espera de H2D; el
traspaso de estado es la última fila. Son relojes del host de llamadas bloqueantes; la
barrera del productor es donde el host espera el trabajo de GPU del fragmento. Desactivado,
no añade trabajo.

Medido con ella (fragmentos de 4,096 filas, 32K, dos nodos, ruta de host USB4): por fragmento
la costura cuesta 4-5 ms de CRC, ~18 ms de cable para 105 MB y ~4 ms de espera de ACK; el
rango 0 nunca espera una ranura de trama. La costura no es el límite. Lo es la etapa A (capas
antes del corte), que además ejecuta el preludio de incrustación/PLE, por lo que con el
reparto par 24/24 es la etapa más lenta. El corte predeterminado es ahora **23**
(`cut-source=measured-default`); `STRIX_QWEN_PF_PIPE_CUT=24` restaura el reparto par. Barrido
de cortes (logits iguales bit a bit al prellenado en un nodo en todos los brazos): 32K 24:
12.44/12.51/12.50 s, 23: 12.08, 22: 12.31, 21: 12.63/12.65, 20: 13.00; 128K 24: 49.36/50.15 s,
23: 47.55/47.53.
El contrato de 40 capas (Qwen4) usa por defecto el corte entero par **20** (también
`cut-source=measured-default`): su recibo de dispositivo de dos nodos lo midió más rápido que el corte escalado 19
a 32K y 128K, con tokens idénticos a un nodo. `STRIX_QWEN_PF_PIPE_CUT=19` restaura el corte escalado. Sin fijar,
el transporte del par es la ruta host USB4 (`usb4auto`); `--transport usb4gpu` selecciona el intercambio de
dispositivo.

Contabilidad de etapas. El hilo de host de la etapa B vuelve de cada fragmento antes que el
dispositivo, y la cola de dispositivo de cada fragmento (150-170 ms con fragmentos de 4,096
filas) se vaciaba dentro de la espera de la trama siguiente. La etapa B parecía por ello
alrededor de 1.1 s más barata por prompt de 32K de lo que es, y la tubería parecía
desequilibrada, con una segunda etapa ociosa. Una traza de kernels de la etapa B con cortes 22
y 23 muestra el mismo tiempo para cada kernel, incluida la primera capa tras la costura: una
capa más le cuesta a la etapa B exactamente una capa. Ahora la etapa B vacía el dispositivo
antes de esperar una trama: `exposed-seam-wait-ms` es tiempo ocioso real, `gpu-drain-ms` en la
misma línea (la columna `seam-fence` de `STRIX_PAIR_TIMING=1`) es la cola de dispositivo, y el
tiempo de fragmento es el trabajo real de la etapa. El total no cambia (ambas cosas debían
terminar antes de dispersar las filas): 32K 11.61/11.68 s frente a 11.60/11.69 s, logits
iguales bit a bit. Con los números reales las etapas con corte 23 son 10.0-10.1 s (A) y 10.2 s
(B) a 32K: el corte predeterminado está a menos del 1 % de un reparto ideal, así que el tiempo
restante del par es la latencia de tubería de un fragmento, no el equilibrio.

Corte de media capa. `STRIX_QWEN_PF_PIPE_CUT=N.5` corta dentro de la capa N, tras su
subbloque de atención: la etapa A ejecuta la atención de la capa N y la etapa B su mitad de
expertos. La fila de costura es el mismo objeto (cuatro flujos, la salida de la mezcla, cuatro
coeficientes; 25,616 bytes), tomada en la mezcla de hiperconexión de la mitad feed-forward en
lugar de la de atención, y el estado de secuencia de la capa N se queda en la etapa A en el
traspaso. Los logits y los tokens generados tras el traspaso son iguales bit a bit a los de
los cortes de capa entera. Medido a 32K: 22.5: 11.82/11.85 s, 23: 11.61-11.69 s, 23.5:
11.84 s, 22: 12.08 s, por lo que el predeterminado sigue siendo 23; el medio paso sirve para
prompts y modelos cuyos costes por capa sitúan el punto de equilibrio dentro de una capa. Desde
la política de chunks por longitud y los kernels QSA más rápidos, el medio corte 23.5 gana por
debajo de 64K y pierde a 128K (la etapa B tiene 7 de las 12 capas QSA; el bloque de atención que
cede, ~0.3 s a 32K y ~1.65 s a 128K, es menor que la diferencia entre etapas por debajo de 64K y
mayor a 128K), así que sin corte explícito ni archivo de costes `qwen.pair_half_cut`
(`STRIX_QWEN_PAIR_HALF_CUT`, auto: activo por debajo de 65,537 tokens de contexto; `0` mantiene
23, `1` fuerza 23.5) lo elige por prompt (`cut-source=measured-default-half`). Medido exacto /
FAST ms, 23 frente a 23.5: 8K 3,320 / 3,051 frente a 3,285 / 3,003; 32K 11,176 / 10,111 frente a
11,105 / 10,023; 64K 21,604 / 19,634 frente a 21,512 / 19,369; 128K 42,489 / 38,123 frente a
42,714 / 38,404; logits idénticos.

La política de longitud valora los frames con la calibración del par en el que se midió (48 capas,
hidden 2,560). Para otra geometría de modelo cada término se escala desde los dos contratos de
modelo: el trabajo por fila con capas x hidden^2, el coste fijo por chunk con las capas, la
latencia del seam con los bytes por fila del seam y el hand-off por fila con capas x hidden. La
línea de arranque `qwen-pair cost-model source=...` indica el origen: `calibrated`,
`geometry-scaled` (una predicción hasta que ese par tenga su propio recibo) o `measured`, cuando
el archivo de costes lleva un objeto `pipeline` con `fixed_ms`, `ms_per_row`, `seam_ms`,
`handoff_fixed_ms`, `handoff_ms_per_row` y `single_ms_per_row`.

Dos interruptores opcionales cambian el plan de frames, no la aritmética; ambos rangos deben usar
los mismos valores. `STRIX_QWEN_PAIR_OWNER_TILE=native` mantiene en cada rango el owner de tile
de un nodo y ejecuta cada frame del seam como bloque parcial de ese owner, en lugar de compilar
un owner del tamaño del frame (por defecto `frame`). `STRIX_QWEN_PAIR_FIRST_FRAME=<filas>`
(múltiplo de 128 menor que el chunk) o `auto` ejecuta un primer frame más corto; `auto` toma la
elección del modelo de costes, que es ninguna mientras el reparto entre etapas esté equilibrado o
sin medir, porque el tiempo ocioso de un pipeline equilibrado es una etapa de su frame más
grande, esté donde esté. Ambos necesitan un prompt cuyas filas en pipeline estén en la rejilla
de bloques de 128 filas, se rechazan con `STRIX_QWEN_PAIR_FORCE_PIPELINE` y se ignoran en la
línea base. Ninguno tiene todavía recibo en dispositivo. Un
archivo de costes (`STRIX_QWEN_PF_PIPE_COSTS`) puede añadir un objeto `attention` junto a
`layers` (coste por capa del subbloque de atención, mismas unidades); solo entonces el modelo
de costes ofrece también cortes de media capa. El tipo de corte y el equilibrio de media capa
son código compartido (`strix/pair/pipe.hpp`, `strix/pair/balance.hpp`) para cualquier motor
cuyas capas tengan dos subbloques residuales.

Un archivo de costes también pone precio al mapa intercalado (v > 1) por defecto: las filas por capa
del bucket, la cabeza sobre una ventana y el salto de trama medido (`fixed_ms`,
`transfer_ms_per_row`) alimentan `pair::stage_cost_from_layers` (compartido). El ejecutor de etapas
intercaladas ejecuta etapas de capas enteras y rechaza un medio corte (`stage maps run whole-layer
cuts`, también con un `STRIX_PAIR_STAGE_MAP` explícito como `0,6,12,19.5,26,33,40`), así que el mapa
por defecto no ofrece medios cortes (`pair::stage_maps_run_half_cuts` es falso y la línea muestra
`half-cuts=off`). La búsqueda de media capa `pair::balance_map_wall_halves` tiene pruebas de host
para el ejecutor que los ejecute; sin medio corte legal devuelve exactamente el mapa de capas
enteras. Antes, un archivo de costes desactivaba el intercalado. La línea `qwen-pair stage-map-balance=` indica `costs=measured-bucket|compiled` y
`half-cuts=on|off`. Para calibrar un modelo de otra profundidad, usa
`tools/qualification/qwen_pair_costs.py --layers N` (40 para Qwen4 35B-A3B). El mapa solo
reordena ventanas, así que los bits no cambian. El efecto en velocidad es una predicción hasta que haya un
recibo del par con el archivo calibrado.

El empaquetado (rango 0) y la dispersión (rango 1) de la costura movían las filas de cada
fragmento con 3 x 4,096 copias pequeñas de dispositivo (~27 ms por fragmento en cada rango).
Ahora usan una copia con paso por componente (los mismos bytes).

La distancia restante hasta 2x es estructural en una canalización de dos etapas por capas:
el tiempo es aproximadamente (tiempo en un nodo con el tamaño de fragmento de la pareja) / 2 x
(1 + fragmento / petición), más el traspaso de estado (0.11 s a 32K, 0.4 s a 128K). Otro tamaño
para el primer o el último fragmento no lo acorta (el fragmento mayor fija el llenado más el
vaciado), y fragmentos uniformes más pequeños pierden más eficiencia por nodo de la que
ahorran (un nodo a 32K: mosaicos de 4,096 filas 20.6-21.1 s frente a 19.0-20.0 s con 16,384,
todos iguales bit a bit).

## Referencia MTP ligada a la petición y reproducción

Conserve los argumentos calificados de recursos, procedencia y ventana en el archivo
privado `assets/mtp-qualified.argv`, exactamente un argumento por línea. Incluye
`--mtp` y todas las fijaciones necesarias de archivos auxiliares y de destino, la
política y los presupuestos de dispositivo, pero excluye el modelo, la petición, los
indicadores de pareja, las opciones de la referencia y los dos presupuestos de
archivos del host indicados a continuación. Conserve sus opciones numéricas en todas
las órdenes. Aquí no se publica ningún valor de recursos privados. Estas matrices de
Bash describen el lanzamiento completo:

```bash
mapfile -t MTP < assets/mtp-qualified.argv
COMMON=(MODEL.gguf --prompt-ids assets/prompt-32768.ids --context 131072 --generate 128
        "${MTP[@]}" --mtp-golden-max-bytes 34359738368 --mtp-replay-host-bytes 35433480192)
# Captura en un solo nodo; el destino no debe existir previamente.
env -u STRIX_QWEN_PF_PIPE -u STRIX_QWEN_PF_PIPE_DECODE -u STRIX_QWEN_PF_LAYER_RANGE \
  strix-hip-decode-token "${COMMON[@]}" --mtp-golden-dump assets/prompt-32768.golden
SHA=$(sha256sum assets/prompt-32768.golden); SHA=${SHA%% *}
REPLAY=("${COMMON[@]}" --mtp-golden assets/prompt-32768.golden --mtp-golden-sha256 "$SHA")
env -u STRIX_QWEN_PF_PIPE -u STRIX_QWEN_PF_PIPE_DECODE -u STRIX_QWEN_PF_LAYER_RANGE \
  strix-hip-decode-token "${REPLAY[@]}"
# Copie antes exactamente los mismos recursos de referencia/argv/petición/modelo al otro rango.
# Ejecute una vez por nodo, con R igual a 0 y 1 respectivamente:
R=0
STRIX_QWEN_PF_PIPE=1 STRIX_QWEN_PF_PIPE_DECODE=1 STRIX_QWEN_PF_PIPE_CHUNK=4096 \
  strix-hip-decode-token "${REPLAY[@]}" --rank "$R" --transport usb4auto
```

La referencia de 32K contiene 32,767 pares adyacentes de la petición, unos 33.89 GB
para la geometría 2560x4/248320. Reserve la memoria completa de reproducción además
de la memoria del dispositivo y del modelo. Cambie la petición a 1,193 tokens solo
después de capturar y fijar su propia referencia; una referencia de 32K no puede
validar esa petición. Las referencias generadas por el propio motor son evidencia de
calibración, no una calificación independiente de la fidelidad del modelo. Se
rechaza el volcado de una referencia en pareja; la captura se hace en un solo nodo y
la reproducción en pareja.
