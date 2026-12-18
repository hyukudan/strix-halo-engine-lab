# Especificación de un modelo

*[English](model-specification.md)*

Un modelo es una especificación TOML de su checkpoint y de su grafo de ejecución.
Registra la descripción `models/<modelo>.toml` en `models/registry.toml`. Una
declaración ejecutable en `models/spec/` usa `strix-model/v2` y las rutas que la
enlazan la referencian mediante `[exec].spec`. Una descripción `strix-model/v1`
también puede aportar presets y datos de familia a un enlace compilado. Añadir una
fila al registro hace que se pueda seleccionar la descripción.
El [enlace de modelos](thin-model-binding.md) explica cómo conectar una implementación
existente a esa descripción mediante el catálogo de compilación y el adaptador de servicio.

Asigna cada etapa a una operación compartida. Amplía la forma existente con un
trait o una política si el modelo necesita otro operando o epílogo. La familia
aporta los nombres de tensores, la aritmética requerida, las vistas de estado y
los argumentos tipados de lanzamiento. El runtime compartido se encarga de la
carga, la tokenización, los kernels, las cachés, la selección del drafter, la
colocación y el servicio.

## Qué declarar

| Área | Declaración |
| --- | --- |
| Arquitectura | Identidad del modelo y del checkpoint, dimensiones como el número de capas, el ancho oculto, el vocabulario y la geometría de cabezas, y la aritmética requerida. |
| Mapa de tensores | Roles lógicos de los pesos, sus nombres o patrones, sus formas y formatos de almacenamiento. |
| Tipos de capa | Secuencia de capas y clases que seleccionan etapas, como feed-forward denso y mezcla de expertos (MoE). |
| Tipo de atención | Forma de atención por clase de capa y sus parámetros, como la geometría de cabezas, una ventana deslizante o un índice disperso. |
| Enrutamiento MoE | Inventario y número de expertos seleccionados, transformación de puntuaciones y sesgo de selección, orden, normalización y escala de los pesos elegidos. |
| Disposición de KV | Representación, dimensiones, tipo, ámbito y reglas de retención o rollback. El estado recurrente y los índices pueden tener declaraciones propias. |
| Drafters | `[drafter]` declara el tipo, el contrato y el orden de las alternativas. `[drafter.policy]` contiene la búsqueda de activos, la admisión y los ajustes por backend o tier. |
| Tiers y palancas | Tier por defecto, columna de palancas para EXACT, FAST o TURBO y ajustes por backend o tier para KV. Cada palanca tiene identidad versionada, reglas de admisión, recibos, valores por defecto e interruptor de desactivación. |
| Colocación y transferencia de estado | Política de colocación admitida, piezas de estado de prompt transferidas entre rangos, sus dueños y capas, y si sus tamaños son fijos o dependen de filas almacenadas. |

## Cómo lo usa el núcleo compartido

1. El lector de grafos expande las plantillas y clases de capa en etapas ordenadas
   y resuelve los patrones de nombres y las formas de los tensores. El lector
   compartido indexa el checkpoint. La admisión comprueba roles, formas y formatos
   de almacenamiento antes de construir imágenes de operandos.
2. El compilador compartido busca en el catálogo de `data/catalog/` las entradas
   que cumplen los requisitos de cada etapa y ruta. Cada entrada identifica la forma
   de operación, las clases de operandos y almacenamiento, el régimen de filas,
   la exactitud y el lanzador del backend. Los enlaces HIP y CUDA seleccionan las
   entradas admitidas y conectan los argumentos de lanzamiento a la arena y al
   estado del modelo. La admisión rechaza las formas sin soporte.
3. El ejecutor envía el programa enlazado a su backend. CUDA dispone de rutas
   compiladas del catálogo. La integración UNIFY incorpora el lowering de las
   declaraciones TOML de decode de Hy4 Flash e Inkling 2 Mini en HIP. Sus enlaces
   reutilizan llamadas de producción. Cada ruta requiere puertas independientes de
   paridad nativa y de promoción al valor por defecto. El ejecutor de CPU sirve de
   referencia de corrección en host para los grafos y enlaces que admite.

[Lector de grafos](../src/graph/model_decl.cpp) · [Catálogo](../include/strix/exec/catalog.hpp) ·
[Compilador](../src/exec/compiler.cpp) · [Formatos de pesos](engine/weight-formats.md)

El resolvedor de presets elige el tier, la columna de palancas y la política KV
para CLI y servidor. Las tablas de perfiles y los datos de ejecución determinan
qué palancas se aplican. El registro generado en `docs/levers/` enumera sus variables
de entorno. El enlace del drafter lee constantes generadas desde el TOML. La
especulación compartida verifica cada candidato contra el modelo objetivo resuelto.
Cada ruta aplica su orden de alternativas, requisitos de activos y límites de
admisión. Cuando faltan activos, una alternativa elegible de búsqueda puede proponer
tokens desde el contexto ya confirmado. Usa el control de desactivación de la ruta
para comparar con pasos del objetivo solo.

El runtime compartido de sesiones y servicio gestiona los carriles, la KV y la
planificación de peticiones. El planificador de pares usa las declaraciones de
propiedad y extensión para transferir el estado de prompt y los perfiles de dispositivo
para elegir cortes elegibles. La planificación de N rangos describe particiones por
fase y régimen. La política opcional `[multi_device]` gobierna qué formas puede
seleccionar el lanzador. Cada forma ejecutada requiere su enlace de runtime.
[Resolvedor de presets](../src/profile/model_preset.cpp) · [Topología y particiones](engine/topology.es.md) ·
[Lanzador de servicio](engine/session-layer.es.md)

Para cada modelo nuevo, registra `etapa | componente compartido | código de modelo`
y explica por qué la especificación y los enlaces existentes no pueden expresar
cada fichero de familia añadido. Integra primero las extensiones compartidas con
pruebas de identidad para quienes ya las usan. Cualifica el enlace del modelo para
su aritmética, dispositivo y carga de trabajo. [Registro de familias](engine/adding-a-model.es.md) ·
[Tiers y gate v2](methodology.es.md).

## Ejemplo de GLM Flash

Empieza por la [especificación de GLM Flash](../models/glm-5.3-flash.toml). Lee `[dims]`
para la geometría y sigue `[graph]` y `[attention]` para ver el patrón repetido de
atención KDA y DSA y el prefijo feed-forward denso seguido de capas MoE. El adaptador
valida las declaraciones y aporta el mapa de tensores del checkpoint.

En una capa enrutada, `[moe.route]` enlaza el router compartido a la puntuación
sigmoide, el sesgo de selección, la clave de selección por bits ordenados, el orden
ascendente por ID de experto y los pesos renormalizados. Para generación, `[drafter]`
declara el drafter y `[extras.mtp]` describe su capa de predicción.
`[drafter.policy.hip]` y `[drafter.policy.rtx]` guardan la admisión por backend. La ruta
HIP por rango lee el valor MTP declarado y acepta `--mtp 0` para decode sin drafter.
El preset nombra la representación KV latente BF16, selecciona FAST por defecto y
declara columnas EXACT y TURBO explícitas. [Enlace MoE](../src/glm/common/glm_math.hpp)

Para la transferencia del prompt, consulta `pair.state`. La recurrencia y la
convolución KDA son piezas de tamaño fijo de cada rango. El latente DSA, las claves
del índice, los gates y los pools son piezas compartidas cuyo tamaño depende de las
filas del prompt. El planificador de pares usa esos datos para calcular la carga útil
para cada destino. [Enlace de estado de GLM](../include/strix/glm/pair_state.hpp)
