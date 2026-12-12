# Thin model binding

A new shape that fits an existing adapter can use about five files. First
map each stage to a shared operation and check that the adapter already
supports the checkpoint layout, state updates and requested numerics.
A new operator, adapter or numerical identity needs its own implementation
and qualification. Keep those changes separate from the model declaration.

## The five records

| File | Contribution |
| --- | --- |
| `models/<name>.toml` | Describe the checkpoint, defaults, required arithmetic, optional assets and drafter policy. Point `[exec].spec` at the executable declaration when the route uses one. |
| `models/spec/<name>.toml` | Supply the existing graph template, tensor roles, ordered visits, state and draft requirements. A compiled route can omit this file. |
| [Model registry](../models/registry.toml) | Add the ID, name, family, description path, adapter files and actual entry point sources. Use `select = "exact"` for a shape that must be selected by ID or name. |
| [Build catalog](../cmake/families/builtin.cmake) | Add the ID to its family's `DESCRIPTIONS` or `INSPECTION_ONLY` list. Declare a family once. New families can use their own `cmake/families/<family>.cmake` fragment. |
| [Support matrix](../support/matrix.toml) | Record available evidence by format, backend, architecture, OS and function. Keep unsupported combinations unavailable. |

Tests and qualification records are additional. See the [specification](model-specification.md)
and [Inkling2 Mini declaration](../models/spec/inkling2-mini.toml) for concrete stage data.

## Connect a family to the build

This example assumes an existing target that defines
`sample::serve::install_session_service` and a matching registry entry with
`apps/strix_serve_main.cpp` in its `apps` list.

```cmake
strix_register_model_family(
    KEY sample DESCRIPTIONS sample_full INSPECTION_ONLY sample_inspect
    SERVICE sample_session_service ADAPTER sample::serve)
strix_model_launch(sample hip serve apps/strix_serve_main.cpp strix-serve
    MODEL --asset HOST --bind PORT --port SHELL)
```

[The CMake helper](../cmake/StrixModelFamilies.cmake) records candidates even
in a host build. It links only service targets defined by the time the shell is
finalized. An optional `ENGINE_KEY` identifies an installer whose name differs from
the registry family. `HIP_PRODUCTS` and `CUDA_PRODUCTS` list additional installed
tools. A native launch already contributes its executable. The host shell stays
in the core package.

[ModelBinding and LaunchRoute](../include/strix/model_binding.hpp) expose the
generated catalog through `strix_cli`. A launch requires the requested function,
backend and entry point, a matching support record and an installed executable.
A built-in inspection-only ID cannot inherit a sibling's launch. Qwen35 uses
dedicated server binaries. Its catalog entry has no in-process factory.

## Bind a service

The [working CPU example](../examples/skeleton_engine/skeleton_engine.hpp)
uses a private registry so it can run without adding a production family.
[ModelServiceBinding<State>](../include/strix/serve/model_service.hpp) gives
each selection its own validated state. The preparation callback reads options
and validates host metadata. A failed retry discards the previous preparation.
Inspection and construction read the same state through `prepared(selection)`.
The example stores a model name. [ERNIE](../src/ernie/serve/session_service.cpp)
stores its resolved options and asset description. Use `create_scoped` when a
native setup must remain on its owning thread.

Reuse [option readers](../include/strix/option_value.hpp) for raw arguments
and expanded presets. The shared [generation](../include/strix/cli/generation_args.hpp)
and [server](../include/strix/serve/cli_options.hpp) groups leave unrecognized
flags to the binding. Use [SamplingCli](../include/strix/serve/sampling_cli.hpp)
only for supported choices and declare penalty execution when the selected
route can read and transform the required scores.

| Stage | Shared component | Model contribution |
| --- | --- | --- |
| Inspect and bind | [ModelDecl](../include/strix/graph/model_decl.hpp), [weight admission](../include/strix/weight/admission.hpp) | Names, dimensions, allowed wire types, quantization axes and sidecars |
| Plan and execute | [StageGraph](../include/strix/graph/stage_graph.hpp), [compiler](../include/strix/exec/compiler.hpp) | Ordered visits, arithmetic and state views for admitted launch forms |
| Select and commit | [CohortSession](../include/strix/serve/cohort_session.hpp), [row selection](../include/strix/serve/serial_selection.hpp), [stop tokens](../include/strix/serve/stop_tokens.hpp) | Supported score exports, vocabulary bounds, markers and route defaults |
| Serve | [Shell](../include/strix/serve/run.hpp), [session runtime](../include/strix/serve/session_runtime.hpp) | Asset loading, capability limits, dialect and device lifetime |

Inspect the graph before opening a worker. Bind against the actual tensor index,
device capabilities, placement and capacity before execution. Preserve the
declared drafter and target-only switch. Resolve score demand before rank traffic.
A transformed request needs final logits or an admitted equivalent selector.
Record only accepted IDs in history, including an internal terminal ID when the
route requires it. Presentation handles visible output separately.

## Check the binding

With testing enabled, build the CLI, registry and skeleton tests, then run

```sh
cmake --build build --target strix-cli-tests strix-cli-options-tests strix-model-registry-tests strix-model-family-registry-tests session_registry_tests skeleton_engine_tests
ctest --test-dir build -R '^(strix-model-family-.*|strix-cli(-options)?-tests|strix-model-registry-tests|session_registry|skeleton_engine)$' --output-on-failure
```

The [configuration fixture](../tests/model_families/CMakeLists.txt) exercises
late target discovery and rejected registrations. Compare installed commands,
missing assets and unsupported options with the existing route. Run the
family's token, logit, state and complete-workload gates on each device before
publishing support or changing a default.
