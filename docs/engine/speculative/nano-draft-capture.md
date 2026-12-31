# Nano CUDA draft capture

Use `--fast-capture` with `--dump-draft-captures-manifest` or
`--dump-draft-captures` to collect tokens and hidden states for offline
teacher reconstruction. Omit the flag for the original full top-16 capture.

For an on-policy manifest row with P prompt tokens and G generated tokens,
the runner prefills P − 1 tokens in normal prefill chunks. It captures the
last prompt token and each generated token individually. A one-token prompt
starts directly at capture. Teacher-forced rows and single-directory input
retain every supplied position.

| Compact file | Contents |
| --- | --- |
| `tokens.bin` | All input and generated token IDs as int32 |
| `hidden.bin` | FP16 rows of shape [3, 3072] in layer order 2, 20, 39 |
| `greedy_ids.bin` | One int32 device argmax ID per generated token, empty for teacher forcing |
| `on_policy.bin` | One byte, 1 for on-policy and 0 otherwise |

On-policy hidden row j corresponds to token index P − 1 + j. There are G + 1
rows. Trimming at an exclusive token index E keeps the first E − P + 1 rows.
The greedy IDs duplicate the generated suffix for alignment checks. They do
not independently verify teacher logits. Compact output omits `top_ids.bin`
and `top_logits.bin`. Use a reader that understands this layout.

Chunked prefill can change numerical results. Compare generated IDs and
aligned taps with full capture on representative inputs before using the
compact route for training. No device equivalence or speed claim is implied.
