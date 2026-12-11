# Native runtime investigation scope

Comparative studies and source-identified external observations are retained privately
outside Git. Public documentation records independent mathematical contracts,
implementation status, project-owned evidence and qualification gates.

The initial target is gfx1151 on Linux with ROCm/HIP. Research lanes include packed
projections, recurrence, sparse attention, model/state residency, phase-specific integer
matrix execution and qualified USBStream transport. No external performance result
qualifies this engine.

## Research notes and proposals

- [Shared-expert row reuse diagnostic](shared-expert-row-diagnostic.md)
- [Dense Trellis G1](dense-trellis-g1.md)
- [Phase-specific low precision](proposals/2026-10-11-phase-specific-low-precision.md)
- [Execution optimization gates](proposals/2026-10-12-execution-optimization-gates.md)

Use the official model semantics, independent oracles and real native replay. Record
adopted dependency provenance and notices accurately. Published ISA/toolchain references
are hardware documentation, not substitutes for native compiler and execution evidence.
