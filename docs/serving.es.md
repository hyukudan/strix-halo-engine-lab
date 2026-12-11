# Servicio por HTTP

[English](serving.md) · [Español](serving.es.md) · [README principal](../README.es.md)

Esta guía explica cómo elegir un servicio HTTP y exponerlo con seguridad. El [catálogo de modelos](models/README.md)
recoge las colocaciones admitidas y los requisitos de arranque de cada modelo. Los resultados medidos del servicio están en las páginas de los modelos; los contratos de
petición, las opciones y las puertas están en [docs/engine/serving/serving.md](engine/serving/serving.md).

Usa `strix-serve --model MODELO` para una familia con una fábrica de servicio
enlazada. El lanzador lee el registro de modelos e inicia el servicio HTTP
compartido con el adaptador elegido. `--list-models` y `--inspect` muestran las
entradas registradas y la disponibilidad de sus fábricas. `--family-inspect`
delega la validación en la familia enlazada. La CLI y el servidor usan el mismo
resolvedor de perfiles. Con las mismas entradas, modelo, backend, tier y valores
efectivos de palancas, ambos puntos de entrada deben producir la misma salida.
[Lanzador compartido](engine/session-layer.es.md) · [Especificación del modelo](model-specification.es.md)

| Motor | Servidor | Funciones de servicio | Resultados medidos |
|---|---|---|---|
| Qwen3.8-Flash-Next | `strix-hip-decode-token --http-serve` | rutas de chat, completions y Responses sin estado compatibles con OpenAI/Anthropic; slots de petición dimensionados según la memoria (`--http-batch N`); prefill por tiles automático (primero T8192, tiles menores bajo presión de memoria); el decode sigue transmitiendo dentro de los bloques de prompt largos y las peticiones cortas se anidan en un prompt largo en pausa; caché certificada de estado de prefijo; JSON restringido, presupuestos de razonamiento, logprobs, transformaciones de logits, progreso SSE; pool MTP de QSA en el runner único; dos réplicas tras el router TensorMeld | [página de Qwen](models/qwen3.8/README.es.md#how-fast) |
| Par DeepSeek V4.1 Flash | `strix-deepseek41-serve` (uno por rank) | rutas de chat, completions y Responses; calentamiento del servidor y calibración de DSpark; lookahead de Engram entre piezas de prefill; retención acotada de prefijos de agente; cono del decodificador diferido para prompts largos; `--profile default\|fast` | [página de DeepSeek](models/deepseek-v4.1/README.es.md#how-fast) |
| DeepSeek V4.1 Flash, RTX independiente | `strix-cuda-ds41-replica --serve SPOOL` (worker persistente con cola de ficheros) | cada petición idéntica bit a bit a un proceso nuevo; semilla de residencia y precaptura de grafos; caché de sesión | [página de DeepSeek](models/deepseek-v4.1/README.es.md#deepseek-standalone-rtx-results) |
| MiniMax M3.1 Flash | `strix-minimax-serve` | decodificación greedy; admisión automática estructural de DSpark; reanudaciones con plazo, admisión de cortas primero y anidada; sesiones con nombre (`context_length_exceeded` al desbordar) | [página de MiniMax](models/minimax-m3.1/README.es.md#how-fast) |
| Par GLM-5.3 Flash | `strix-glm5-serve` (uno por rank) | rutas de chat y completions con SSE; batching continuo de hasta ocho peticiones, los tokens de cada petición son iguales a los de la misma petición servida sola; MTP exacto con una petición, verificación MTP por lotes desde dos (`STRIX_GLM_SERVE_G2=0` la desactiva); prefill por chunks con prioridad al decode (`--prefill-chunk`, 0 lo desactiva); caché exacta de prefijos de prompt, 4 GiB por rank por defecto (`--prefix-cache-gib 0` la desactiva) (filas medidas: caché de prefijos desactivada; 8 prompts de chat cortos integrados con la plantilla de chat de GLM, 22–59 tokens de prompt (media ~33), hasta 128 tokens greedy cada uno, arranque con barrera) | [página de GLM](models/glm-5.3/README.es.md#glm-serve) |
| Nemotron 3.5 Bolt E4B | `strix-gemma4-serve` | batching continuo de hasta ocho peticiones de chat (`STRIX_G4_SERVE_SLOTS`), los tokens de cada petición son iguales a los de la misma petición servida sola; drafter MTP y búsqueda en el prompt con una petición; `--profile default\|fast\|quality` | [página de Nemotron](models/nemotron-3.5-bolt-e4b/README.es.md#how-fast) |
| Qwen4-35B-A3B | `strix-serve --model qwen4-35b-a3b` | HTTP nativo en HIP usa el sidecar 1207 verificado y un prompt de calibración al arrancar. | [Procedimiento de arranque](models/qwen4-35b-a3b.md#start-http) |
| Hy4-flash | `strix-serve --model hy4_flash` | Disponible en HIP para un nodo, un par por capas o TP2. FAST por defecto. | [Requisitos y pruebas por ruta](models/hy4-flash/README.es.md#modos-de-servicio) |

Qwen en un nodo con un recipe MTP de sidecar explícito (por ejemplo
`recipes/qwen-distill-g-yarn.mtp-bundle.json`): las ventanas de verificación del recipe necesitan una
organización fija del objetivo (17 flags, entre ellas `--virtual-q8-lm-head --prefetch-q8-lm-head`) y un
golden de calibración volcado con el comando por tiles. El servidor nombra cualquier flag que falte antes
de cargar el modelo. Los dos comandos, verificados en un nodo Strix Halo de 124 GiB con el objetivo
UD-Q4_K_XL de 111,3 GB, están en
[engine/serving/serving.md](engine/serving/serving.md#one-node-explicit-sidecar-mtp-recipe).

## Exposición de los servidores

DeepSeek V4.1 usa chat sin razonamiento cuando la petición omite la elección.
`--default-thinking on|off` cambia ese valor del servidor (por defecto `off`).
La petición tiene prioridad mediante `enable_thinking` (también en
`chat_template_kwargs`) o `thinking.type` en Messages; `reasoning_effort: "none"`
desactiva el razonamiento. `GET /v1/capabilities` informa de `default_thinking`.

En DeepSeek, `--prefix-cache-disk-mb` fija el límite del nivel de disco. La cuota
del directorio compartido es el mayor de ese límite y 4096 MiB; con valor 0 el
nivel y la cuota no tienen límite. Se mantienen el mínimo libre de 16384 MiB y
el máximo de 128 MiB de payloads pendientes. Un nivel lleno expulsa sus estados
menos usados y termina sus borrados antes de reservar otra escritura; no expulsa
otros espacios de nombres. Véase el [contrato de caché](engine/serving/prefix-state-cache.md).

La admisión de captura de prefijos de DeepSeek usa el plan compartido del modelo:
solo las capas fuente de KV aportan KV e índices comprimidos, según su ratio
(890 bytes por token en V4.1), más 4 bytes por ID de token. Los anillos y las
copias transitorias mantienen sus márgenes conservadores. Un desbordamiento de
la predicción satura el tamaño y no permite admitir con un cálculo reducido.

MiniMax permite reutilizar prefijos residentes para peticiones sin sesión mediante
`STRIX_MM_SERVE_PREFIX=1` en ambos rangos; sigue desactivado por defecto y en baseline.
Solo reutiliza bloques alineados a 2 chunks de prefill (`--max-rows` x 2,
8192 tokens por defecto), nunca filas producidas por decode. Ambos rangos deben usar
la misma configuración. Las peticiones anidadas y los contextos DSpark hacen prefill
completo; las operaciones de sesión invalidan el registro. Se informa de los tokens
reutilizados y de `capabilities.prefix_cache` en `/api/status`. Es una opción experimental:
quedan pendientes las puertas de dispositivo de tokens completos, logits y estado.

Qwen y DeepSeek publican las funciones ejecutadas en `GET /v1/capabilities`; el objeto `strix` de cada respuesta
indica la política de muestreo solicitada frente a la efectiva. En todos los servidores (Qwen, DeepSeek, MiniMax) los
campos de generación no admitidos devuelven 400 indicando el campo. MiniMax decodifica de forma greedy: una temperatura
positiva se acepta y se indica como ignorada en `timings.sampling_note`. Qwen admite JSON restringido exacto respecto a su objetivo restringido, presupuestos de thinking, logprobs,
transformaciones de logits y progreso SSE. Los presupuestos/transformaciones son políticas declaradas que cambian tokens;
los logprobs/el progreso conservan los tokens. La selección de políticas usa ventanas MTP admitidas equivalentes al serial o
la alternativa serial; `--http-selection-mtp off` fuerza esta última. Véanse los
[contratos de peticiones de chat](engine/serving/serving.md#chat-requests) y la
[salida restringida](engine/serving/serving.md#constrained-json-output).

Los servidores HTTP (`strix-hip-decode-token --http-serve` y `strix-deepseek41-serve`) escuchan en loopback salvo que
`--http-bind` indique otra cosa. No tienen TLS propio. La autenticación es una única clave compartida opcional:
con `--http-api-key-file FILE` todas las rutas de API y de administración (completions, `/admin/drain`, `/admin/import-state`)
necesitan `Authorization: Bearer <key>` o `x-api-key: <key>`; sin ella, el servidor acepta cualquier cliente. `/health`,
`/metrics` y `/api/status` responden sin la clave. Los cuerpos, las peticiones en cola y las conexiones abiertas están acotados
(`--http-max-queue`, `--http-max-connections`). Los servidores HTTP cierran una petición que no se ha recibido
por completo en 60 segundos (408; más un segundo por cada MiB de cuerpo) y dan por desaparecido a un cliente que no
acepta datos durante 60 segundos, cancelando su generación. Las peticiones con un encuadre ambiguo (Content-Length en
conflicto, cualquier Transfer-Encoding, línea de petición o nombres de cabecera mal formados) se rechazan con 400/501.
Los cuerpos de petición que se están recibiendo o atendiendo comparten un presupuesto de 256 MiB (503 con Retry-After
cuando está lleno), y un cuerpo de petición puede contener como máximo 2,097,152 valores JSON. Mantenga los servidores en loopback o en una red privada y ponga
los clientes remotos tras un front end que autentique, como el router de [TensorMeld](https://github.com/hyukudan/tensormeld)
o su canal de control; los ranks DeepSeek de dos nodos intercambian tensores por el enlace USB4, y la división RTX
(puerto TCP de la etapa del pipeline) y los servidores de expertos usan TCP sin más: ninguno de ellos lleva autenticación, por lo que deben
permanecer en un cable directo o en una red privada.

## Residencia de la KV residente

`STRIX_SERVE_KV_LAZY` elige la KV residente perezosa del decodificador residente compartido (hoy lo enlaza
Inkling 2): los carriles servidos se reservan cuando una petición los necesita y no todos al cargar, y los
presupuestos que los sirven leen la memoria libre acotada por la del host. El valor por defecto sigue al backend:
activado en HIP/Linux con un dispositivo integrado gfx1151 (la KV vive en la memoria del host), desactivado en CUDA
(KV ansiosa y su política de capacidad INT8 sin cambios) y en cualquier otro dispositivo HIP. Un `0` o `1` explícito
manda en todos los backends. Al arrancar se imprime una línea con el valor y su origen, p. ej.
`[serve] STRIX_SERVE_KV_LAZY=1 origin=default:hip-gfx1151-integrated` (`env` si está fijado, `default:eager` en otro
caso). Los tokens generados son los mismos; el interruptor solo cambia la residencia en memoria.

## Ronda especulativa de profundidad completa

`STRIX_SERVE_FIXED_ROUND=1` (apagado por defecto) compone la ronda especulativa ancha existente en una sola ruta
servida en CUDA FAST/TURBO: cada carril propone 7 tokens en cada ronda, la cohorte verifica carriles x 8 filas
rellenadas a la escalera de cubos anchos (hasta 512 filas) con programas reproducidos, y el borrador sucesor corre
en el mismo programa encadenado. Pone a `1` por defecto `STRIX_SERVE_WIDE_VERIFY`, `STRIX_CUDA_FAST_GROUPED_MOE` y
`STRIX_SERVE_SPECULATIVE_REPLAY` (un `0` o `1` explícito de cualquiera sigue mandando) y concede la profundidad
completa en vez de ponerle precio a cada ronda. CUDA admite la verificación ancha con el paso residente de decode
y una cabeza tensor fija. El interruptor pone `STRIX_RESIDENT_DECODE_STEP=1` por defecto, desactiva de forma
predeterminada la cabeza W8A8 del paso y solicita la cabeza tensor del modelo. FAST suele seleccionar A16 fija.
La cabeza de TURBO, que varía según el número de filas, impide la verificación ancha. Una cabeza W8A8 fija
explícita puede cumplir el requisito. El interruptor enlaza la imagen MoE agrupada con cualquier número de
carriles configurados. `STRIX_CUDA_FAST_GROUPED_MOE=0` explícito desactiva la ronda fija con `moe-regime-packed`.
La primera ronda rellenada de cada cubo imprime `strix-wide-verify-round/v1 ... missing=none engaged=1`.
EXACT no cambia e HIP rechaza la ronda fija. El servicio seleccionado imprime `strix-fixed-round/v2 state=... reason=...`
después de admitir la verificación ancha. Si el plan admitido no admite dos carriles de profundidad fija, el recibo
indica `state=off reason=wide-verify-unavailable` y el servicio usa su planificación habitual. Las filas de verificación usan la misma aritmética fija por fila que
el decode normal, así que los ids no dependen del ancho vivo.

`STRIX_SERVE_FIXED_ROUND=shape` usa el grafo ancho de CUDA cuando cada carril activo puede verificar ocho filas
en una pasada con borradores residentes. Los tramos cortos pasan por el planificador de profundidad habitual.
El grafo admite carriles vacíos dentro de la banda de filas de la cabeza activa. Por defecto la cabeza usa
`STRIX_INK_TENSOR_HEAD=1` con la banda INT8 en los programas anchos: FAST fija `STRIX_CUDA_TENSOR_HEAD_ALL_ROWS=wide`
(W8A8 por encima de 16 filas; las pasadas estrechas de 16 filas o menos conservan la cabeza BF16 y su criba, así una
petición de un carril hace el trabajo del control sin la opción). TURBO en CUDA usa por defecto la misma forma `wide`;
`STRIX_CUDA_TENSOR_HEAD_ALL_ROWS=1` vuelve a la cabeza INT8 en todas las filas (W8A16 hasta 16 filas y W8A8 por
encima). Una banda de profundidad fija con nombre que cubre todos los carriles
configurados (`STRIX_SERVE_FIXED_DEPTH=512`, fijada por el programa CUDA TURBO `STRIX_SERVE_PRESET=wide`) ya ejecuta
cada carril a profundidad 7 en el programa de cohorte mixto; entonces la opción queda apagada
(`reason=named-depth-band`).
El paso residente de decode se controla de forma independiente. CUDA requiere atención dividida por filas,
verificación agrupada y una continuación DFlash reproducible. Con un solo carril configurado, la opción se rechaza
antes de aplicar esos valores predeterminados. El servicio registra la admisión y los cambios de forma con
`strix-fixed-round-shape/v1 width=... status=captured|narrow reason=...`. Para comparar la aritmética con la ronda
desactivada, comprueba las identidades de la cabeza, los expertos, la atención y la KV.

## Profundidad servida fija

`STRIX_SERVE_FIXED_DEPTH=1` (desactivado por defecto) aplica la regla de especulacion de referencia a la ronda
ordinaria del cohorte servido: cada carril vivo de una ronda por lotes (dos o mas carriles) recibe 7 borradores en
cada paso, limitados solo por los limites estructurales (filas de verificacion, filas fisicas por pasada, ventana,
posiciones y tokens restantes de cada carril). Se omiten la puerta de coste medida, la tabla de precios de arranque,
el selector de profundidad y el suelo de especulacion. Las rondas anchas siguen con `STRIX_SERVE_FIXED_ROUND`; EXACT conserva su forma de ronda. El
arranque imprime `strix-fixed-depth/v1 fixed_depth=on depth=7 cap=structural cost_gate=bypassed served_block=<0|1>
round_proposer=<0|1>`; las rondas estables muestran `reason=fixed-depth` en `strix-lane-cost/v1`. Solo planificacion:
los tokens generados son los del modelo objetivo.
Un numero de filas de al menos 16 sustituye la banda del motor (`[drafter.policy.fixed_depth_rows]`) por esa banda:
un programa de servicio fija su limite de ancho con un solo valor, p. ej. `STRIX_SERVE_FIXED_DEPTH=512` da 7
borradores a cada carril de toda ronda por lotes de hasta 64 carriles vivos (64 x 8 filas) y conserva el precio por
encima; `strix-fixed-depth-band/v1` muestra `band_rows=512 max_width=64 source=env-band`. Las rondas fijas nunca
consultan la guarda del suelo de especulacion.
Bandas de modelo: Qwen4 35B-A3B fija `[drafter.policy.fixed_depth_rows] hip = 512` en la ruta cohorte HTTP HIP en FAST
y TURBO (EXACT, quality y la ruta baseline conservan el precio): su ventana de verificacion incumbente calcula todo
borrador ofrecido y rellena un carril sin borrador hasta un propietario de dos filas, asi que un borrador descartado por
precio se calcula y se tira. `STRIX_SERVE_FIXED_DEPTH=0` restaura el precio.

Rondas de cola (`STRIX_SERVE_TAIL_DEPTH`, activado por defecto con la profundidad fija, `0` conserva 7 siempre):
cuando los carriles vivos ya no llenan la ronda fisica (vivos x 8 < filas fisicas), la ronda propone una sola
profundidad para todos sus carriles, la de mas tokens esperados por milisegundo. Los tokens esperados salen de la
aceptacion verificada de cada carril por posicion; el precio de una forma es su tiempo real de ronda en esta
ejecucion, o la cotizacion de arranque de esa anchura escalada por real/arranque en una forma de la misma anchura
ya ejecutada. Una forma sin precio no es candidata y 7 sigue siendo la opcion por defecto. Estas rondas indican
`reason=fixed-depth-tail`. Con `STRIX_SERVE_RECEIPT=1` cada ventana ocupada termina con una linea `serve run`:
`steady_tok_s` (rondas del cohorte maximo), `tail_tok_s` y `tail_share` (rondas menores posteriores), `whole_tok_s`
sobre `wall_ms`, `steady_basis=step_wall` y `tail_rounds` / `tail_trimmed`. Nunca EXACT; solo planificacion.

## Ronda servida encadenada

`STRIX_SERVE_ROUND_CHAIN=1` (apagado por defecto, FAST/TURBO) hace que una ronda de profundidad fija ya estable de la
cohorte servida corra como un solo programa capturado: filas del objetivo, cabeza, prefijo voraz en el dispositivo,
respuesta, avance en el dispositivo de la frontera del drafter de cada carril y el draft sucesor. Las propuestas de la
ronda siguiente se calculan mientras el host lee la respuesta, confirma y planifica. Requiere una banda explicita de
`STRIX_SERVE_FIXED_DEPTH` y entra cuando los mismos carriles verificaron las mismas filas tres rondas completas
seguidas; una cohorte que admite o vacia carriles conserva la ronda de dos envios. El arranque imprime
`strix-round-chain/v1 state=<on|off> reason=...`; al cerrar, la misma etiqueta informa `rounds`, `chained`,
`prepared`, `launched`, `reused`, `missed` y `stretches`. Solo CUDA. Solo planificacion: las filas de verify corren el mismo programa.

## Grupos de prompts junto a carriles que decodifican

`STRIX_SERVE_DECODING_GROUP_ROWS=<filas>` (0 por defecto = desactivado; el programa CUDA TURBO wide fija 8192; EXACT
nunca lo usa) permite que un grupo de prompts separado, formado mientras hay carriles decodificando, use las pasadas
de grupo del ejecutor (pasadas x filas por miembro, como maximo `<filas>`) y hasta 64 miembros, como la rafaga en
frio. Sin el, ese grupo contiene un solo trozo de prompt (128 filas por defecto en CUDA), y una rafaga de prompts
cortos se prellena de uno o dos por ronda. El arranque imprime
`strix-decoding-group/v1 rows=<n> reason=<bound|exact|rolling-prefill>`. Solo planificacion: cada miembro ejecuta su
clase de ruta en solitario, como en cualquier grupo de prompts.

## Drenaje de prellenado

`STRIX_SERVE_PREFILL_DRAIN=<tokens>` (0 por defecto = desactivado; solo opcional hasta repetir su recibo CUDA TURBO junto a los grupos de prompts; EXACT nunca
lo usa) permite que las pasadas de prompt separadas gasten hasta ese numero de filas de prompt antes de la siguiente
ronda de decodificacion. Sin el, un prompt que no viaja en el forward de decodificacion ni entra en un grupo recibe
una pasada por ronda, y una rafaga de 64 peticiones necesita unas 64 rondas para llenar el cohorte. Con el, la ronda
espera mientras otro prompt admitido cabe en el presupuesto restante, y la rafaga entra en una iteracion. El arranque
imprime `strix-prefill-drain/v1 tokens=<n> reason=<bound|exact|rolling-prefill>`. Solo planificacion: cada prompt
ejecuta la misma pasada que ejecutaria solo; solo se mueve el limite del paso.

## Lecturas adicionales

- [Servicio por HTTP](engine/serving/serving.md): contratos de petición, decode por batch, prefill de prompt
  predeterminado, salida restringida, políticas de planificación medidas.
- [Memo de tokens del prompt](engine/serving/token-memo.md): un turno que reenvía su historial solo codifica la cola nueva.
- Protección de prefijos en cola (servidor Qwen, `STRIX_PREFIX_QUEUE_PROTECT=1`, desactivada por defecto): una petición
  en espera retiene el estado de prefijo compatible más largo de la caché para que el desalojo no lo descarte antes de admitirla.
- [Caché de estado de prefijo](engine/serving/prefix-state-cache.md) y
  [composición del prefill de servicio con la caché de prefijo](engine/serving/serving-prefill-prefix-cache.md).
- [Cualificación de la caché de prefijo de DeepSeek](engine/serving/ds41-prefix-cache-qualification.md),
  [admisión automática de DSpark en el servicio](engine/serving/dspark-auto-qualification.md),
  [caché de sesión de MiniMax](minimax/session-cache.md),
  [caché de sesión de DeepSeek en RTX](models/deepseek-v4.1/rtx-session-cache.md).
- [Varias peticiones en un bucle de decode](engine/scheduling/multi-request-cohort.md),
  [decodificación con muestreo](engine/decode/sampled-decoding.md),
  [assets de release](operations/release-assets.md), [preflight de arranque](operations/startup-preflight.md),
  [salud del servicio](operations/service-health.md).
