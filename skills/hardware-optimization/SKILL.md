---
name: hardware-optimization
description: Bring up a GPU target, audit backend admission, optimize shared kernels or qualify multi-device inference in strix-halo-engine-lab. Use for new architectures and regressions on existing targets.
---

# Hardware optimization

## 1. Establish what exists

Read AGENTS.md. Record target architecture, hardware family, backend, topology, model, route, phase and shape. Keep hardware family separate from model family. Start with the [owner map](references/common-core-map.md). Inspect the HIP pattern even when porting to another backend.

- Compare `include/strix/hip/arch.hpp`, `include/strix/hip_arch_caps.hpp` and `cmake/StrixHipArchs.cmake` for device traits, compiler guards and actual build selection.
- Trace `include/strix/lowprec/capability.hpp` and `include/strix/exec/catalog.hpp` through the selected binding. Check CUDA, Intel, Metal or Vulkan owners in the map for equivalent decisions.
- Track hardware support, compiler support, compiled image, runtime admission and measured qualification separately per operation. Mark gaps explicitly. For a missing backend, scope a minimal shared operation and refusal tests first.

## 2. Choose one owner

Verify paths with `git ls-files` and trace callers before editing. Follow a stage from TOML through the catalogue to launch. Extend the nearest shared family with a trait or policy. Keep scheduling and numerical contracts shared across backends. Land shared work off main separately before model bindings. Prove identity for every existing consumer.

## 3. Preserve qualified routes

Guard builtins at compile time with existing capability checks. Derive lane masks, reductions, fragment layout and scratch use from the target. Test unknown devices, absent builtins, invalid shapes and resource overflow. Before launch, check actual device, image, operands, layout and limits. Refuse with operation, target, failed requirement and available admitted alternatives. Never silently change arithmetic. Compile incumbent, new and supported mixed targets and compare untouched kernel machine code.

## 4. Bound the change

Use one isolated worktree and one writer per slice. Define owned paths, acceptance tests and stop condition. Start with `git status -sb`. Avoid overlapping agents, unrelated cleanup and generated churn. Use [one phase prompt](references/agent-prompts.md) at a time.

Calibrate locally. Never transplant tuning tables between UMA, HBM3E and GDDR7 devices. Keep incumbent defaults. Register every environment switch through `include/strix/env_flags.hpp` using `strix::envcfg::flag`, `integer` or `choice`. Record effective values and an individual off switch. Keep CLI and server resolution aligned.

## 5. Run one experiment

1. Freeze commit, build flags, compiler, driver, hardware, clocks/power, running kernel and applicable IOMMU PerfOpt setting. Keep IOMMU enabled. Fix assets, profile, prompt IDs, cache state, drafting, capacity and batch. Capture the incumbent reference and baseline separately for prefill and decode.
2. Estimate lower bounds from bytes / measured bandwidth and operations / measured peak for the operand class. Compare the larger bound with device time. Inspect traffic and utilization for bandwidth or compute pressure, host gaps for launch overhead and exposed rank waits for communication. Label estimates as predictions.
3. Pick one limiting factor, one change and one falsifiable prediction. Inspect generated instructions, registers, spills and occupancy. Run a no-model correctness and timing bench before candidate model execution.
4. Gate before timing the workload. EXACT requires bitwise equality (0 ULP, including bit checks for signed zero and NaNs). Compare complete token IDs and logits or state digests. Name BASE when no bitwise host reference exists. Missing evidence leaves the route unqualified.
5. For changed bits use `python3 -B tools/strix-gate/gate_v2.py qual --help` and follow AGENTS.md for FAST or TURBO. Freeze held-out classes, exact and evaluation-order null arms, KL, top-1 and dNLL, plus MoE replay and free routes where applicable. Keep timing prompts separate. Require a final PASS and measured gain in the enabled regime.
6. Interleave same-build A/B runs with one switch, restarting cached readers and ranks together. Discard the first request after each load. Compare medians and spread on complete workloads. Record raw runs, effective configuration, identity evidence, bottleneck, verdict and rollback privately outside Git. Promote only qualified regimes through the shared resolver.

## 6. Merge checklist

From the repository root, set BUILD_DIR to the configured build and TEST_REGEX to the affected tests verified with CTest discovery.

```sh
python3 -I -B tools/ci/check_layering.py
python3 -B tools/env_switch_census.py --check --root .
ctest --test-dir "$BUILD_DIR" -N
ctest --test-dir "$BUILD_DIR" --no-tests=error --output-on-failure -R "$TEST_REGEX"
git diff --check
```

Run relevant unit and device tests. Require a clean build with `-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror`, green CI, consumer identity evidence and independent diff review with GO. Report skips and blockers. Keep private receipts and review correspondence outside Git. Include Docs and Home lines in the PR.

For a concrete two-device sequence see the [MI350P roadmap](references/examples/mi350p-gfx950-roadmap.md).
