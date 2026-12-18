# TierStream expert placement

The shared host planner reads the model's `[tierstream]` table. DS41 embeds its
declaration at configure time. Rebuild after changing that file.

- `layer_weights` has one positive integer per expert bank, in descriptor order.
  Each tier uses highest averages independently and keeps the seed order within
  a bank. Omitting weights preserves global seed order.
- `pin_experts` and `fixed_experts` are additive lists of zero-based
  `[bank, expert]` pairs. `fixed_layers` pins entire banks. Fixed experts take
  resident slots first and remain protected when temporary prompt holds end.
  The CLI adds pairs with `--pin-experts 0:7,2:14`. IDs are global before EP slicing.
- `units_per_layer` describes unequal bank widths. Uniform models use their
  routed expert count or `experts_per_layer`.
- `moe_layers` maps backbone banks to model layers. By default a hybrid
  pattern selects the predecessor of each E, otherwise all layers participate.
  `extra_banks` counts trailing banks such as MTP.
- `guard_layers` extends the union of each Engram layer and its predecessor
  when present. This metadata is available to placement tools. Loading a model
  does not rewrite existing stripe manifests.

## Restart files

On HIP, pass `--native-experts DIR/desc.json --residency-save FILE` and use
`--residency-seed FILE` on restart. Both are opt-in. A single rank writes FILE.
EP2 writes FILE.rank0 and FILE.rank1. Each rank prefers its suffixed seed if
present and otherwise filters FILE. Saved keys retain global IDs. Shutdown
writes a temporary file before renaming it and logs failures on stderr.
CUDA retains its automatic seed and save selection.

A v2 file starts with a single header line followed by whitespace-separated
bank and expert pairs in descending priority.

```text
tierstream/residency-v2 sha256=<model-digest> layers=2 units_per_layer=3,5 n=3
1:4 0:2 1:0
```

The digest and full geometry must match. The reader also accepts
`ds41-residency-v1` with uniform widths and flattened keys. Both backends
write v2. A seed affects placement only and contains no model weights.
