# Strix documentation

<a id="getting-started"></a>
<a id="models"></a>

## Install and run

- [Get started](getting-started/README.md) with requirements, installation, build and tokenization. [Español](getting-started/README.es.md)
- [Choose a model](models/README.md) and check the [support matrix](support-matrix.md) for your hardware, weights and entry point.
- [Inspect a launch](getting-started/strix-cli.md) or look up [native options](getting-started/engine-reference.md).
- [Start an HTTP server](serving.md), [choose a two-node mode](engine/serve/two-node.md) or [connect a USB4 pair](pair-setup.md).
- [Choose a profile](quality/README.md) or [override a runtime setting](toggles.md).

<a id="performance"></a>
<a id="operations"></a>
<a id="reference"></a>
<a id="engine-serving"></a>

## Operate and measure

- [Operations](operations/README.md) covers deployment, memory, observability and service health.
- [Benchmarking](benchmarking/README.md) covers reproducible workloads, published records and historical campaigns.
- [Serving](engine/serving/README.md) links to the API contract, request scheduling and caches.
- [Reference](reference/README.md) covers route status, formats, timing definitions and provenance.

<a id="architecture-normative"></a>
<a id="engine-kernels"></a>
<a id="engine-decode"></a>
<a id="engine-prefill"></a>
<a id="engine-speculative-decoding"></a>
<a id="engine-scheduling"></a>
<a id="engine-transport-usb4-and-multi-node"></a>
<a id="decisions-and-evidence"></a>
<a id="research"></a>

## Contribute

- [Architecture guide and all 16 chapters](architecture/README.md#documents) set the normative contracts.
- [Engine implementation](engine/README.md) maps shared components and family adapters.
- [Prefill](engine/prefill/README.md), [speculative decoding](engine/speculative/README.md) and [kernels](engine/kernels/README.md) cover the corresponding implementation areas.
- [Write a model specification](model-specification.md), [bind a checkpoint](engine/adding-a-model.md) or [add a family](adding-an-engine.md).
- [Decision register](decisions/decision-register.md) and [evidence register](decisions/evidence-register.md) record design choices and their basis.
- [Research](research/README.md) covers investigations and proposals.

## Implementation controls

- **Loading and batching** · [`STRIX_DS41_PREPARED_LOAD`](models/deepseek-v4.1/prepared-load.md), [`STRIX_DS41_BATCH_ROWS16`](models/deepseek-v4.1/batch-rows16.md) and [`STRIX_PROMPT_BATCH`](engine/prefill/prompt-batch.md).
- **Verify-window kernels** · [`STRIX_HC_PERSISTENT`](engine/kernels/hc-persistent-window-rows.md) and [`STRIX_QWEN_SHARED_DOWN_NARROW`](models/qwen3.8/shared-down-r8.md).
- **Experimental scheduling and transport** · [`STRIX_MTP_CONTROLLER`](engine/speculative/mtp-depth-controller.md), [`STRIX_MTP_BATCH_JOINT`](engine/scheduling/joint-serving-windows.md) and [`STRIX_DIST_STAGED_READY_BYTES`](engine/transport/staged-readiness.md).

Index labels indicate a document's purpose. **Active** pages describe current use or contracts. **Implementation** pages explain mechanisms and test scope. **Historical** pages describe earlier revisions. **Research** pages describe experiments or proposals with their applicable gates.
