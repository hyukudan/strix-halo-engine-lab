# MAGI-2 rank packs

Build the CPU target `magi2_build_rank_pack`. Inspect the checkpoint first.

```sh
magi2_build_rank_pack --model ./checkpoint --rank 0 --dry-run
magi2_build_rank_pack --model ./checkpoint --rank 0 --output ./rank0
magi2_build_rank_pack --model ./checkpoint --rank 0 --output ./rank0 --verify
```

Use rank 1 for heads 8 through 15. Rank 0 owns heads 0 through 7.
Omitting the rank selects all heads. To stripe all heads across two volumes,
use a new directory on each volume and repeat the same arguments with
`--verify` to compare the completed files.

```sh
magi2_build_rank_pack --model ./checkpoint --output ./primary/pack --stripe ./secondary/pack
```

Dry runs and verification without an output directory read only the source
index and headers. Verification with output reads the source payload and
compares every output byte and file length. Writes require new directories
with existing parents. Interrupted writes can leave partial files.

Each `experts.bin` contains headerless records in routed layer, head and
expert order. Each record occupies 432 consecutive 4 KiB pages in
`slot_offsets` order. The striped RankPack constructor takes the primary
and secondary expert paths followed by the fixed path and aggregate budget
after the single-rank plan. Routed layers 0 and 1 go to primary, layer 2 to
secondary, repeating for each group of three.

The primary directory holds `fixed.bin` and `fixed.index`. Each index line
contains a C++ quoted tensor name, byte offset and byte length. All remaining
tensors, including global secondary tables, are copied in name order.
Each half-rank pack replicates this entire file. Use `uma::Layout::replicated`
for the two-rank plan or pass `fixed_bytes` as the replicated count to
`uma::plan_bytes` for split admission. RankPack checks lengths only.
Keep the rank identity with each directory and verify against the intended
rank before deployment.
