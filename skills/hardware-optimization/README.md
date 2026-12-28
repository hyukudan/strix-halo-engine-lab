# Hardware optimization quick start

Give Claude Code, Codex or Antigravity the entire `skills/hardware-optimization/` directory and access to the matching repository checkout. Direct the agent to read the repository AGENTS.md and [SKILL.md](SKILL.md) first. Explicit file instructions work without automatic skill discovery.

1. Find the backend and shared owner in the [common core map](references/common-core-map.md).
2. Copy one [phase prompt](references/agent-prompts.md). Replace `<TARGET_ARCH>` with the compiler target, `<FAMILY>` with the GPU family, `<BACKEND>` with the execution backend and `<TOPOLOGY>` with device count and observed links. Add the model, route and workload.
3. Review the evidence before advancing. Share the next prompt with the prior findings. Keep private measurements outside Git.

For two AMD MI350P cards, start with the [gfx950 roadmap](references/examples/mi350p-gfx950-roadmap.md).
