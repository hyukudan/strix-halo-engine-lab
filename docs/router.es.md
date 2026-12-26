# strix-router: un motor por nodo, una sola dirección para los clientes

Cuando un modelo cabe en la memoria de un solo nodo, ejecuta un motor completo en cada nodo y pon `strix-router`
delante. Cada réplica independiente conserva su ancho de banda de memoria y su capacidad de prefill.
El enlace solo transporta HTTP. Para modelos que necesitan las dos memorias, registra únicamente el líder.

El router es un binario aparte. El [enrutamiento adaptativo](engine/serving/adaptive-cluster.md) es opcional.
Usa una calibración para dos réplicas completas o para un único líder con el modelo repartido. La ejecución
conjunta requiere que ambos procesos implementen el protocolo de cambio de modo.

## Arranque

```sh
# en cada nodo: el servidor habitual, por ejemplo en el puerto 8080
# en el nodo al que hablan los clientes:
strix-router --listen 0.0.0.0:8090 \
    --replica http://NODO_A:8080 --replica http://NODO_B:8080
```

Los clientes usan `http://ROUTER:8090` con las mismas rutas, cuerpos y credenciales (las cabeceras se reenvían).

Con `--description models/<nombre>.toml` el router resuelve antes la sección `[multi_device]` del modelo con el mismo
resolver que `strix run|serve --device-count N`: solo arranca si el modelo admite la forma `replica` para ese número de
endpoints, e imprime `effective-multi-device {...}` (forma, rangos, cable, regla, motivo). Un modelo sin la sección, o
un solo endpoint, se rechaza con el motivo. `--profile exact|fast|turbo` fija el tier de esa comprobación.
Declaran la forma los modelos cuyo motor entero cabe en un nodo: `inkling2-mini`, `qwen3.8-flash-next`, `qwen3.8-27b` y
`nemotron-3.5-bolt-e4b` (single + replica), y `hy4-flash` junto a sus formas de par, donde sólo `--placement replica`
la elige.
La admisión por política resuelve cada endpoint, rechaza las direcciones que coinciden (incluidos el ámbito y
el puerto) y exige un `worker_instance_id` distinto en la ruta de estado de cada worker. El router conserva la
dirección de socket que devolvió el ID de cada worker. Las consultas posteriores excluyen las entradas con
IDs duplicados o ausentes. Los workers anteriores que carecen de este campo funcionan sin `--description`.

Para endpoints IPv6 con ámbito, usa `http://[fe80::1%25eth0]:8080` como URI o `[fe80::1%eth0]:8080` como endpoint
sin esquema. Un ámbito numérico es el índice de la interfaz local.

## Colocación (por defecto)

1. Una sesión con nombre (`/v1/sessions/<id>/...`, cabecera `X-Session-Id` o campo `session_id` del cuerpo) vuelve a
   la réplica que la tiene.
2. Si no, la réplica que ya vio el tramo inicial más largo del prompt (hashes de bloques de 1 KiB), salvo que esté
   más de una petición más ocupada que la otra. El hash de cada bloque cubre todo el prompt hasta él, así que basta
   el bloque más profundo que el router aún tiene anotado: una conversación larga conserva su réplica aunque otro
   tráfico sustituya algunos de sus bloques anteriores en la tabla (`--affinity-entries` entradas; un prompt más
   nuevo sustituye a uno más antiguo).
3. Si no, la réplica menos ocupada (`slots_busy + queue_depth` del `GET /api/status` de cada réplica, y las
   peticiones que este router colocó en ella y aún no han terminado).

Sesiones. Una generación vincula su sesión a la réplica donde se ejecuta; la tabla guarda `--affinity-entries`
sesiones en conjuntos de ocho, y una sesión nueva sustituye a la menos usada recientemente de su conjunto solo
cuando el conjunto está lleno. Las peticiones de control nunca vinculan ni mueven una sesión: una orden de sesión
(`checkpoint`, `park`, `resume`) sigue el vínculo, y la que una réplica responde con éxito vincula la sesión a esa
réplica (así aprende un router reiniciado dónde vive una sesión); una orden respondida con 404 no vincula nada.
`DELETE /v1/sessions/<id>` se envía a todas las réplicas sanas, porque una sesión que se movió mientras su réplica
estaba fuera existe en las dos. La respuesta es un éxito si alguna réplica la borró (primero la del vínculo); si
no, la respuesta de esa réplica; si no, la primera. `X-Strix-Fanout` lleva el número de réplicas que respondieron.
Una réplica que no está sana en ese momento no recibe el borrado y conserva su copia. Los vínculos viven en la
memoria del router: tras reiniciarlo, una sesión se localiza de nuevo con su siguiente orden respondida con éxito,
o se coloca por carga.

Una réplica que deja de responder, o que informa `failed` o `draining`, no recibe nada nuevo. Una petición solo se
mueve a otra réplica cuando la conexión fue rechazada, antes de enviar un solo byte; después, un fallo se devuelve al
cliente (502, o un stream que acaba sin su terminador) y nunca se reintenta, así que nada se genera dos veces.

Capacidad de KV: las peticiones de generación reservan `tokens estimados x bytes de KV por token` en la réplica
donde se colocan hasta que terminan, contra el `kv_bytes_free` que informa ese worker. Por defecto (el preset `optimal`, abajo) se
reserva el crédito publicado por los workers mientras todos los workers sanos lo publiquen;
`--kv-bytes-per-token 0` (y `--preset incumbent`) deja la capacidad de KV fuera de la colocación. `--kv-bytes-per-token N` fija
los bytes por token; `--kv-bytes-per-token worker` toma el valor que un worker publica en la capacidad de su estado
(`kv_bytes_per_token`, el mayor entre las réplicas sanas) y no reserva nada mientras ninguno lo publique. Un worker
publica `kv_bytes_per_token` y `kv_bytes_total` junto a `kv_bytes_free` cuando sirve desde un pool de KV
compartido: el tamaño del pool y sus bytes por posición, redondeados hacia arriba (el servidor de DeepSeek V4.1
arrancado con `pool_positions`). Un worker que no informa KV libre no publica ninguno de los dos, y con la reserva
activa nunca se elige un worker cuyo KV libre se desconoce, así que usa `worker` solo cuando todas las réplicas
publican los tres campos (consulta `GET /api/status` en un worker). La estimación incluye el `max_tokens` de la
petición, así que con la reserva activa una petición mayor que el KV libre de todos los workers recibe un 503. Una sesión con nombre
recibe un 503 reintentable mientras su réplica, sana, no tenga sitio.

## Políticas de colocación

Las políticas siguientes están cubiertas por pruebas de host y por un recibo de dispositivo de dos nodos. El preset
por defecto (`optimal`) activa el trabajo por precio, la guarda de réplica libre y el tope de slots; cada una
conserva su propio interruptor de apagado, y `--preset incumbent` recupera la colocación anterior completa. Una
política solo cambia dónde y cuándo se reenvía una petición, nunca lo que calcula un worker.

| Interruptor | Desactivado (`--preset incumbent`) | Activado |
|---|---|---|
| `--work-aware` / `--work-aware=tokens` | cuenta peticiones | suma de las estimaciones de tokens pendientes por réplica (el significado anterior de `--work-aware`) |
| `--work-aware=priced` | cuenta peticiones | milisegundos esperados a partir de dos libros y dos estimadores en vivo (abajo) |
| `--idle-peer-guard` | una réplica ocupada conserva una petición con prefijo compartido | una réplica libre la toma, salvo que la ocupada siga siendo claramente más barata (abajo) |
| `--slot-cap` | reenvía por encima del `slots_total` de un worker | nunca coloca más generaciones en un worker que su `slots_total`; el resto espera en la cola de admisión |

`--no-work-aware`, `--no-idle-peer-guard` y `--no-slot-cap` apagan una política del preset por defecto.

### Un solo interruptor: `--preset optimal` (por defecto)

`--preset optimal` activa a la vez las tres políticas de arriba: `--work-aware=priced --idle-peer-guard --slot-cap`.
También usa el crédito de KV que publican los workers (`--kv-bytes-per-token worker`), pero solo mientras **todos**
los workers sanos publiquen `kv_bytes_per_token` y `kv_bytes_free`. Si algún worker no publica ninguno de los dos,
el router no reserva KV. Esto difiere de un `worker` explícito, que nunca elige un worker cuya KV libre se desconoce.
`--preset incumbent` recupera la colocación anterior: cuenta peticiones, sin guarda, sin tope y sin reserva de KV.

Un interruptor explícito de la misma política prevalece sobre el preset, en cualquier posición de la línea de
órdenes. `--preset optimal --no-slot-cap` da el preset sin el tope.
`--preset optimal --kv-bytes-per-token 0` da el preset sin reserva de KV, y
`--kv-bytes-per-token worker` recupera el significado explícito más estricto. El preset es el valor por
defecto desde que un recibo de dispositivo de dos nodos lo cualificó; `--preset incumbent` es su apagado.
`GET /router/status` y `--print-effective-config` informan de `policy_preset` y `kv_reservation` (`off`, `config`,
`worker` o `worker-if-every-worker-publishes`). Al arrancar, el router imprime la política resuelta en una línea
`strix-router policy {...}`.

```sh
strix-router --listen 0.0.0.0:8090 --preset optimal \
    --replica http://NODO_A:8080 --replica http://NODO_B:8080
strix-router --replica http://NODO_A:8080 --replica http://NODO_B:8080 --preset optimal --print-effective-config
```

### Guarda de réplica libre (`--idle-peer-guard`)

Una réplica ocupada que tiene el prefijo de una petición la cede a una réplica libre, salvo que conservarla sea
claramente más barato.

- Con `--work-aware=priced` se comparan las dos réplicas en lo que las distingue: el prefill que la petición tiene
  por delante en la réplica ocupada más la parte de su propio prompt que no está en caché allí, el término de
  cohorte y cualquier diferencia de velocidad de decode. El decode que ambas pagarían por igual queda fuera. La
  réplica ocupada conserva la petición mientras ese coste sea menor que `--guard-cost-ratio` (0.85) veces el de la
  libre. Así, una conversación cuyo prompt está en caché sigue en su réplica sea cual sea su `max_tokens`, una
  petición detrás de un prefill sin terminar del mismo prefijo va a la réplica libre (dos peticiones de una ráfaga
  caen una en cada una) y un prefijo que es una parte pequeña del prompt (un prompt de sistema compartido) no
  retiene la petición.
- Con las políticas de conteo y de suma de tokens el router no ve ni fase ni precio: la réplica ocupada conserva
  la petición solo cuando el prefijo coincidente tiene al menos 16 bloques (4096 tokens estimados con el tamaño de
  bloque por defecto).
- `--guard-min-prefix-tokens N` fija el prefijo coincidente más corto que conserva una réplica ocupada, en ambos
  casos. El valor por defecto `0` escala con `--block-bytes`: un bloque con la política por precio, 16 bloques con
  las demás.

### Colocación por precio (`--work-aware=priced`)

Cada réplica tiene un libro de prefill (tokens de prompt colocados cuyo primer token no ha llegado) y un libro de
decode (peticiones en curso). Una petición va a la réplica con el menor

```
J(r) = (prefill_en_curso[r] + (1 - fraccion_en_cache[r]) * prompt) * prefill_ms_por_ktok[r] / 1000
     + (1 + cohort_dilation * slots_decode[r]) * salida * ms_por_token[r]
```

A igual coste gana la réplica con menos peticiones en curso, después (lanzamientos en par) la que tiene más KV libre
en pasos del 5 % y más slots, y por último un turno rotatorio.

- `--cohort-dilation X` es la ralentización del decode por cada petición que ya decodifica en la réplica. Es una
  propiedad de un motor en un dispositivo, así que el router no trae ningún valor: por defecto es `0` (el decode se
  valora sin término de cohorte) y un despliegue que la haya medido la declara.
- Las dos velocidades las mide el router en los streams SSE de generación (`text/event-stream`). El primer **evento
  de token** de un stream pasa su prompt del libro de prefill al de decode y da una muestra de tiempo hasta el primer
  token; el intervalo entre el primer y el último evento de token, dividido entre los eventos intermedios, da una
  muestra por evento. Un evento de token es un evento SSE que lleva salida: un evento llamado `*.delta` o
  `content_block_delta`, o un trozo `data:` sin nombre cuyo `choices[].delta` contiene `content`,
  `reasoning_content`, `reasoning` o `tool_calls` no vacíos, o cuyo `choices[].text` no está vacío. Las tramas de
  comentario (`: progress {...}`, `: keepalive`), los eventos que un worker envía antes de terminar el prefill
  (`response.created`, `response.in_progress`, `message_start`, el primer trozo vacío) y `[DONE]` ni son un primer
  token ni se cuentan. Un evento puede llevar varios tokens, así que la estimación por evento compara réplicas que
  ejecutan lo mismo; no es una cifra de tokens por segundo.
- Una petición de generación que no es un stream SSE (`"stream": false`, o un stream delimitado por líneas) se
  coloca y ocupa su slot, pero no da muestra y permanece en el libro de prefill hasta que termina.
  `GET /router/status` las cuenta en `unmeasured_generations`.
- La primera muestra de una réplica tras arrancar el router, tras sustituirse el worker y tras volver a estar sana
  se descarta (`--estimator-warmup-samples N`, 1 por defecto): la primera petición tras una carga no es una
  velocidad.
- Una estimación que no recibe muestras nuevas envejece: tras `--estimator-stale-placements N` (32 por defecto)
  colocaciones en otras réplicas mientras esta estaba libre, vuelve a valorarse como la réplica más rápida, recibe
  una petición y la muestra de esa petición sustituye a la estimación antigua. Una sola muestra mala no puede, por
  tanto, dejar una réplica fuera de la rotación. Con `0` una estimación no envejece nunca.

### Tope de slots y cola de admisión (`--slot-cap`)

Solo las peticiones de generación (`POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
`/v1/sessions/<id>/generate`, `/api/chat`, `/api/generate`) ocupan un slot. Cualquier otra petición
(`GET /v1/models`, capacidades, estadísticas de caché, tokenize, órdenes y borrados de sesión) se reenvía al momento
y ni cuenta para el tope ni espera por él. Una petición de control tampoco anota nada: ni un vínculo de sesión ni
su cuerpo como prompt en caché.

Con todos los workers en su tope, una petición de generación espera a que termine otra: como mucho `--max-queued N`
peticiones (por defecto cuatro veces los slots de los workers sanos, `0` = sin cola) durante como mucho
`--queue-timeout-ms N` (30000 por defecto), y después `503` con `Retry-After`. Mientras haya peticiones esperando,
una petición nueva entra en la cola detrás de ellas en lugar de tomar directamente un slot liberado. La cola sirve
primero el prompt más corto, y cada milisegundo de espera cuenta como `--queue-aging-tokens-per-ms X` (8 por
defecto) tokens menos. La ventaja de un prompt corto está acotada por la mitad del tiempo máximo de cola, sean
cuales sean las longitudes: a una petición solo pueden adelantarla las que llegan durante la primera mitad de su
tiempo máximo, así que un prompt muy largo no queda sin servir tras un flujo continuo de prompts cortos.

## Arranque desde `strix serve --pair` y `strix-serve --pair`

Los dos lanzadores arrancan este binario con `--pair`, la descripción del modelo, `--listen` (a partir de
`--host`/`--bind` y `--port`) y los dos endpoints `--replica`. Las demás opciones del router salen de la propia
tabla de opciones del router (`include/strix/serve/router_options.hpp`), de modo que un arranque en pareja llega a
los mismos interruptores que una invocación directa. Pasa las opciones del router antes de `--` (con `strix serve`)
o después de `--` (con cualquiera de los dos lanzadores). Las opciones que fija el lanzador (`--listen`, `--replica`,
`--pair`, `--description`, `--profile`, `--print-effective-config`) se rechazan ahí, igual que las opciones del
motor. Da las opciones del motor a los workers. `--placement replica` elige la forma de réplica declarada de un
modelo que no la tiene por defecto. Una opción del router sin `--pair` se rechaza por su nombre.

```sh
# arranque recomendado en dos nodos (un worker por nodo, arrancados con el mismo pack, tier y opciones)
strix serve qwen4-35b-a3b --pair --replica http://NODO0:8080 --replica http://NODO1:8080 --port 9000 \
    --preset optimal
strix-serve --model qwen4-35b-a3b --pair --replica http://NODO0:8080 --replica http://NODO1:8080 --port 9000 \
    -- --preset optimal
# inspeccionar la orden y la política resuelta sin arrancar nada
strix serve qwen4-35b-a3b --pair --replica http://NODO0:8080 --replica http://NODO1:8080 --preset optimal --dry-run
strix serve qwen4-35b-a3b --pair --replica http://NODO0:8080 --replica http://NODO1:8080 --preset optimal \
    --print-effective-config
```

## Paridad HTTP y CLI

El router solo cambia dónde y cuándo se reenvía una petición. Un worker detrás de él calcula exactamente lo mismo
que cuando se le llama directamente. Por eso las funciones de generación se configuran en cada worker, que las
resuelve con el mismo resolver que la CLI de una sola petición de su familia.

| Función | CLI (`strix run`, CLI del motor) | Worker HTTP (`strix serve`, `strix-serve`, servidor del modelo) | A través de `strix-router` |
| --- | --- | --- | --- |
| `--profile exact\|fast\|turbo` | resolver compartido `strix::profile` | el mismo resolver; `strix-serve` y `strix serve` reenvían el tier | tier de admisión del router con `--description`; los workers conservan el suyo |
| Palancas que cambian bits (entorno y registro de palancas) | `strix::levers` / `envcfg` | el mismo lector en el proceso servidor; puerta de paridad `strix-serve-cli-parity-tests` | sin cambios (los bytes se reenvían) |
| Precisión `--kv` | se reenvía al motor | se reenvía al motor | sin cambios; con `--preset optimal` el router reserva el crédito de KV publicado |
| Drafters (MTP, DFlash, lookup) | activos por defecto donde el drafter está enlazado | el mismo valor por defecto en HTTP; filas por familia en la puerta | sin cambios |
| `--pair-mode` | resolver de `strix run\|serve` | resolver de `strix-serve` (la misma función) | arranca los workers con él; el router lo rechaza |
| Interruptores del intercambio en pareja (`STRIX_*_XPORT_FMT`, run-ahead) | resolver de valores por defecto del rango | el mismo resolver en el main del servidor | sin cambios |
| `--loop` / `--loop-exit` | resolver compartido de loop | resolver compartido; se reenvía en cada traspaso nativo | rechazado (opción del worker) |
| Caché de prefijos, sesiones, semilla y temperatura de muestreo | no aplica o por petición | por petición en el worker | sesiones y prefijos conservan su worker (afinidad) |
| Políticas del router | no aplica | no aplica | `--preset optimal` o interruptores sueltos; `strix serve --pair` los reenvía |

## Comprobación

- `GET /health`: 200 mientras haya al menos una réplica sana.
- `GET /router/status`: por réplica, salud, capacidad, peticiones en curso, ambos libros y ambos estimadores, y cómo
  se colocaron las peticiones (`by_session`, `by_prefix`, `by_load`, `by_fanout` para los borrados de sesión); la
  política activa (`policy_preset`, `work_policy`,
  `idle_peer_guard`, `slot_cap`, `kv_reservation`, `cohort_dilation`) y los contadores de la cola (`queued`, `queued_total`,
  `queue_timeouts`, `queue_rejected`, `unplaced`, `unmeasured_generations`).
- Cada respuesta reenviada lleva `X-Strix-Replica: <índice>`; la respuesta a un borrado de sesión lleva además
  `X-Strix-Fanout: <réplicas que respondieron>`.

## Opciones

`--poll-ms` (periodo de sondeo del estado, 250 por defecto), `--connect-timeout-ms` (2000), `--idle-timeout-s`
(0 = sin límite), `--block-bytes` (1024), `--affinity-entries` (4096), `--max-connections` (256),
`--status-target` (`/api/status`), `--description` (ninguna: sin comprobación de admisión), `--profile` (el
`presets.default` del modelo), `--kv-bytes-per-token` (0 = sin reserva de KV; `worker` = el valor publicado por los workers),
`--preset` (`optimal`) y los interruptores de política de la sección anterior. Las opciones con valor aceptan
también `--nombre=valor`. `--print-effective-config` imprime la política resuelta como `router` (con
`--description`, junto a la admisión de réplicas) y no arranca nada.

## Vuelta atrás

Para `strix-router` y apunta los clientes de nuevo al servidor de un nodo. En los nodos no se cambió nada. Para
volver a la colocación anterior, reinicia el router con `--preset incumbent` (o con el interruptor `--no-*` de
una política).

## Límites

Sin TLS ni autenticación propia: enlázalo a una interfaz de confianza, igual que los servidores. Los cuerpos de las
respuestas se reenvían sin cambios; con `--work-aware=priced` el router lee el entramado SSE de los streams de
generación para cronometrar los eventos de token, y nada más.
