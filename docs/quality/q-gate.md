# Q-gate for optional quality levers

Q-gate qualifies explicitly selected quality policies such as selective contrastive
lookahead and looped depth. Gate v2 governs numerical levers in the performance tiers.

Freeze the held-out inputs and the SHA-256 of the evaluation plan before capture.
For each v2 window freeze both ordered ID sequences (context and held-out labels)
by length and SHA-256, plus the runner's `window_input_sha256` binding the two.
A label-only plan requires a new dry capture. See the [plan format](../../tools/strix-gate/README.md).
Record task classes, model and tokenizer identities, resolved arm
configurations, scorer, warm protocol and seeds. Compare four arms on paired prompts
with deterministic decoding or paired seeds.

| Arm | Policy |
| --- | --- |
| Ref | Lever off, native reference. |
| Cand | Candidate and its declared trigger policy. |
| Null-Rand | Same candidate work on a seeded selection. In aligned windows it must trigger on exactly as many rows as Cand. |
| Null-Pass0 | Structural control with no extra depth, contrast or lookahead effect. |

## Evidence and verdict

- Run at least 800 complete task pairs per class across factual, math, code edit
  and long reasoning. Compare correctness by class. The class rules include a
  predeclared hard subset for math and a statistically significant win over all
  three controls for long reasoning.
- For each task, capture generated tokens through the answer and wall time to
  answer. Interleave warm arms, record the order and retain any reasoning-close
  position. The candidate-to-reference token count ratio must be at most 1.00
  for totals and 1.02 for the median and p90 of each class. At most 1% of pairs
  may turn a correct answer into an incorrect one while using under 60% of its
  original tokens or closing reasoning before 60% of its original close position.
- On held-out teacher-forced windows, capture triggered positions, complete raw
  logit digests, top-1 IDs and reference-label NLL. A bypass in Cand or Null-Rand
  must match Ref bit for bit. Null-Pass0 must bypass every row and match all
  three reference fields. If either Ref or Null-Pass0 supplies generated task
  IDs, both must supply identical sequences. For MoE, capture routes for Ref, Cand and Null-Rand
  on the same candidate-triggered prefixes. The per-window ratio of candidate to
  null route flips must be at most 1.5.
- Keep PASS, FAIL, UNRESOLVED, reference HOLD and invalid evidence distinct. PASS
  requires passing aligned-window checks and all four task classes.

The candidate is judged against Ref for factual, math and code-edit accuracy.
Long reasoning uses all three paired comparisons.

| Class | Accuracy rule |
| --- | --- |
| Factual | Delta at least −1 percentage point with a nonnegative lower 95% paired bootstrap bound. |
| Math | Delta at least −1 percentage point and a net gain on the frozen hard subset, with a strictly positive lower 95% bound on that gain. |
| Code edit | Delta at least −0.5 percentage points. |
| Long reasoning | Positive net wins against Ref and both null arms, with Bonferroni-adjusted sign-test p below 0.05 for each. |

Answer timing is reported as medians, p90 and paired candidate-to-reference
ratios. The gate uses token-length budgets and reports time without a pass threshold.

## Current status

The READY runner binds Inkling 2 Mini SCL and reuses a resident model across arms.
The latest CUDA pilot checked rewind identity and capture parity. A subsequent READY
build adds dry input digests and per-arm MoE route capture. Full device capture and
the held-out verdict remain pending.
[Adaptive depth and pilot scope](adaptive-depth.md#measurement).
