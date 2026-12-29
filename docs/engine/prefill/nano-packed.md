# Nano packed prompt prefill

`STRIX_NANO_PACKED_PREFILL=1` opts into experimental single-device CLI prefill
with `--distinct-prompt-files`, concurrency above one and target-only text
generation under FAST or TURBO. The default is off. EXACT, drafting, embedding
overrides and window-ring execution retain their existing paths.

Each pass shares projection and expert work across unpadded rows. Attention
uses lane-local KV prefixes. The register GDP scan walks each segment's
16-row tiles and carries history and memory across pass boundaries. Only
completed lanes enter the batched head. The packed prefill timer covers all
prompts, while the serial CLI timer covers the first prompt.

Batched shapes and the register scan can change rounding. Native state,
token, quality and end-to-end timing checks remain pending.
