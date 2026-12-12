# Model specification

*[Español](model-specification.es.md)*

A model is a TOML specification of its checkpoint and forward pass. Register its
`models/<model>.toml` description in `models/registry.toml`. An executable declaration
under `models/spec/` uses `strix-model/v2` and is referenced by `[exec].spec` on routes
that bind it. A `strix-model/v1` description can also supply presets and family data
for a compiled binding. Creating a registry row alone adds a selectable description.
See [Thin model binding](thin-model-binding.md) for the build catalog, service
adapter and tests that connect an existing implementation to that description.

Map each stage to a shared operation. Extend its existing form with a trait or policy
when the model needs a different operand or epilogue. The family supplies checkpoint
tensor names, required arithmetic, state views and typed launch arguments. The shared
runtime owns loading, tokenization, kernels, caches, draft selection, placement and serving.

## What to declare

| Area | Declaration |
| --- | --- |
| Architecture | Model and checkpoint identity, dimensions such as layer count, hidden width, vocabulary and head geometry, and any model-required arithmetic. |
| Tensor map | Logical weight roles, their checkpoint names or name patterns, their shapes and their storage formats. |
| Layer kinds | The layer schedule and the classes that select stages, such as dense feed-forward layers and mixture-of-experts (MoE) layers. |
| Attention kind | The attention form for each applicable layer class and its parameters, such as head geometry, a sliding window or sparse indexing. |
| MoE routing | The expert inventory and selection count, the score transform and any selection bias, and the order, normalization and scale of the selected weights. |
| KV layout | The key/value state representation, dimensions, data type, scope and retention or rollback behavior. Recurrent and index state can have their own declarations. |
| Drafters | `[drafter]` declares the kind, model contract and any ordered arm list. `[drafter.policy]` holds asset discovery, admission limits and backend or tier settings used by the binding. |
| Tiers and levers | The default tier, the lever column selected for EXACT, FAST or TURBO, and any backend override or tier-specific KV policy. A lever is a named execution option. Its registry entry carries the versioned identity, admission conditions, receipts, defaults and off switch. |
| Placement and state transfer | Admitted placement policy, prompt state pieces passed between ranks, owners and layer coverage, and whether extents are fixed or depend on stored rows. |

## How the shared core uses it

1. The graph reader expands templates and layer classes into ordered stages and resolves
   tensor name patterns and shapes. The shared reader indexes the checkpoint. Admission
   checks tensor roles, shapes and storage formats before constructing operand images.
2. The shared exec compiler matches stage and route requirements to the catalogue in
   `data/catalog/`. Entries identify operation form, operand and storage classes, row
   regime, exactness and backend launcher. The HIP and CUDA bindings select supported
   entries and bind their launch arguments to the arena and model state. Unsupported
   operation forms are rejected at admission.
3. The executor submits the bound program for its backend. CUDA has compiled catalogue
   paths. The executable TOML lowering on HIP covers decode declarations for Hy4 Flash
   and Inkling 2 Mini in the UNIFY fold. Their binders reuse production calls. Native
   parity and default promotion are separate gates for each route. The CPU executor
   provides a host correctness reference for its supported graph and bindings.

[Graph reader](../src/graph/model_decl.cpp) · [Exec catalogue](../include/strix/exec/catalog.hpp) ·
[Exec compiler](../src/exec/compiler.cpp) · [Weight formats](engine/weight-formats.md)

The preset resolver selects the tier, lever column and KV policy for CLI and serving.
The profile tables and runtime facts determine which levers apply. The generated registry
in `docs/levers/` inventories their environment switches. The drafter
binding reads constants generated from the model TOML. Shared speculation verifies
every candidate against the resolved target. Each route applies its declared arm
order, asset requirements and eligibility limits. When model assets are unavailable,
an eligible lookup arm can propose from committed context. Use the route's
run-time off control to compare against target-only steps. Shared
session and serving code own lane lifetimes, KV and request scheduling. The pair planner
uses ownership and extent declarations for prompt-state hand-off and device profiles
for eligible placement cuts. N-rank planning describes partitions per phase and regime.
The optional `[multi_device]` policy controls which forms a launcher may select. Each
selected execution form must have a runtime binding.
[Preset resolver](../src/profile/model_preset.cpp) · [Topology and partition forms](engine/topology.md) ·
[Shared serve shell](engine/session-layer.md#shell-build-and-inspection)

For each new model, record `stage | shared component | model-specific code` and explain
each family file that the specification and existing bindings cannot express. Land shared
extensions first with identity evidence for existing consumers. Qualify the model binding
on its own arithmetic, device and workload. [Family registration](engine/adding-a-model.md) ·
[Tiers and gate v2](methodology.md#tiers-and-gate-v2).

## Worked example: GLM Flash

Start with the [GLM Flash specification](../models/glm-5.3-flash.toml). Read `[dims]` for
the model geometry, then follow `[graph]` and `[attention]` through the repeating KDA and DSA
attention pattern and the dense feed-forward prefix followed by MoE layers. The family
adapter validates these declarations and supplies the checkpoint tensor map.

For a routed layer, `[moe.route]` binds the shared router to sigmoid scoring, a selection
bias, an ordered-bit selection key, ascending expert ID order and renormalized weights.
For generation, `[drafter]` declares a model drafter and `[extras.mtp]` describes its prediction
layer. `[drafter.policy.hip]` and `[drafter.policy.rtx]` keep backend-specific
admission settings. The HIP rank route reads the declared MTP default and accepts
`--mtp 0` for target-only decode. The preset names the native KV representation as a BF16 latent and selects FAST by
default, with explicit EXACT and TURBO lever columns.
[GLM routing binding](../src/glm/common/glm_math.hpp)

For prompt hand-off, read `pair.state`. The KDA recurrence and convolution state are
fixed-size pieces owned by each rank. The DSA latent, index keys, gates and pools are
shared pieces whose extent depends on the prompt rows. The shared pair planner uses those
records to determine the payload for each destination.
[GLM pair binding](../include/strix/glm/pair_state.hpp)
