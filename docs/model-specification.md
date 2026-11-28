# Model specification

A model specification describes the checkpoint and the forward pass to bind to the shared
core. Start with the model's tensor roles and the stages that use them. Record the model's
required arithmetic and state layout so that the binding preserves its reference behavior.

## What to declare

| Area | Declaration |
| --- | --- |
| Architecture | Model and checkpoint identity, dimensions such as layer count, hidden width, vocabulary and head geometry, and any model-required arithmetic. |
| Tensor map | Logical weight roles, their checkpoint names or name patterns, their shapes and their storage formats. |
| Layer kinds | The layer schedule and the classes that select stages, such as dense feed-forward layers and mixture-of-experts (MoE) layers. |
| Attention kind | The attention form for each applicable layer class and its parameters, such as head geometry, a sliding window or sparse indexing. |
| MoE routing | The expert inventory and selection count, the score transform and any selection bias, and the order, normalization and scale of the selected weights. |
| KV layout | The key/value state representation, dimensions, data type, scope and retention or rollback behavior. Recurrent and index state can have their own declarations. |
| Drafters | The candidate proposal kind and, where applicable, its weights, graph, target activations it reads and state it shares. |
| Tiers and levers | The default tier, the lever column selected for EXACT, FAST or TURBO, and any backend override or tier-specific KV policy. A lever is a named execution option. Its registry entry carries the versioned identity, admission conditions, receipts, defaults and off switch. |
| Pair layout | The prompt state pieces passed between ranks, their owners and layer coverage, and whether their extent is fixed or depends on stored rows. |

## How the shared core uses it

The graph declaration reader expands templates and layer classes into stages and resolves
tensor name patterns and shapes. It can inspect the declaration by itself or check its tensor
requirements against a checkpoint index at load time. The backend catalogue supplies the
operation, decoder and state layout keys used for
admission. The generic CPU executor uses the stage graph, bound weights and planned state to
compile execution with the kernels supplied by its binding.
[Graph declaration reader](../src/graph/model_decl.cpp) · [Generic CPU executor](../src/exec/generic_engine.cpp)

The preset resolver selects the tier, lever column and KV policy. The engine's registry
and runtime facts determine which levers apply. EXACT preserves the reference bits. FAST
levers require quality and workload qualification, and TURBO is opt-in. The shared
speculation code selects and verifies drafts. The pair planner uses ownership and extent
declarations to plan prompt-state hand-off. The optional `multi_device` policy describes
placement forms and when to select them.
[Preset resolver](../src/profile/model_preset.cpp) · [Pair planner](../include/strix/pair/state_owners.hpp)

The model files in `models/` also carry family descriptions and preset data. For a family
description, the adapter validates architecture fields against the compiled contract and
supplies any bindings that are expressed in code.
[Family registration guide](engine/adding-a-model.md)

## Worked example: GLM Flash

Start with the [GLM Flash specification](../models/glm-5.3-flash.toml). Read `[dims]` for
the model geometry, then follow `[graph]` and `[attention]` through the repeating KDA and DSA
attention pattern and the dense feed-forward prefix followed by MoE layers. The family
adapter validates these declarations and supplies the checkpoint tensor map.

For a routed layer, `[moe.route]` binds the shared router to sigmoid scoring, a selection
bias, an ordered-bit selection key, ascending expert ID order and renormalized weights.
For generation, `[drafter]` names a model drafter and `[extras.mtp]` describes its prediction
layer. The preset names the native KV representation as a BF16 latent and selects FAST by
default, with explicit EXACT and TURBO lever columns.
[GLM routing binding](../src/glm/common/glm_math.hpp)

For prompt hand-off, read `pair.state`. The KDA recurrence and convolution state are
fixed-size pieces owned by each rank. The DSA latent, index keys, gates and pools are
shared pieces whose extent depends on the prompt rows. The shared pair planner uses those
records to determine the payload for each destination.
[GLM pair binding](../include/strix/glm/pair_state.hpp)
