# Experimental exact prefill schedules

Rotated input staging and packing use the asynchronous gather stream by
default for row-split pairs with full external expert coverage. Set
`STRIX_DS41_PREFILL_OVERLAP_INPUT=0` to use the main stream or `1` to
request overlap on eligible rotated layers with partial coverage. Grouped
passes, tasks and diagnostic timing retain the main stream.

With separate passes the shared expert can run during input exchange.
On a staged joint pass with full coverage it runs after the peer half-sum
send starts and before the receive wait. Both schedules keep the original
shared input and the canonical summation order.

`STRIX_DS41_PREFILL_SKIP_NORM_SUMS=1` omits the signed A8 group sums
at prefill RMSNorm sites where consumers use only codes and scales.
The output buffers remain allocated. The HIP layer fixture compares
the retained values and the layer prefill bench times both forms.

Set either switch to `0` to restore its original schedule. Both honor
`STRIX_DS41_BASELINE=1`. Native identity and paired timing remain pending.

`STRIX_DS41_PREFILL_SLABS=1` permits attention calls of up to 256 rows. The
default call limit stays 64. A prefill without an explicit nondefault window
selects 64, 128 or 256 rows from its row bound and projection chunk size; the
selected window divides the chunk and is reduced further to bound total
attention-lane scratch to 2 GiB. This bound includes scores, keys, query prep,
partials and tickets; row buffers and candidate masks are separate.
`STRIX_DS41_PREFILL_WINDOW` overrides the
selection. The selected window also defines row ownership in distributed
prefill and is fixed before scratch allocation. The decode window remains eight
rows. Compression, key visibility, key tiles, chunk boundaries, softmax and
chunk combination retain their existing per-row arithmetic.

Dense and routed prefill use the split-K kernels. The unsplit-tile switch measured
slower on the current kernels and has been removed. The resource-based tile candidates
in `ds41_prefill_tuning.hpp` (dense outputs, routed rows, down stage) are
provisional and not wired into dispatch. They are not a measured tuning table.

The integer group products, 32 class chains, separate floating-point scale
products/additions, reduction tree, clamped SwiGLU and A8 rounding are unchanged.
An output tile changes which block owns an output, not its arithmetic sequence.
Neither switch selects a lower precision numerical contract.

Before enabling either switch by default, compare complete workload results and
timings on the target device. Slab scratch is proportional to the selected rows
times the context bound and attention lane count; increasing the slab is not a
free increase in batching. Export/import and continuation gates must retain the
same live attention state.

### Resumable USB4 half sums

Set `STRIX_DS41_PREFILL_OVERLAP_USB4=1` on both ranks before starting
resumable row-split prefill. Default off. Each distributed task run votes
the switch with its peer before the first unit; a mismatch fails the run. This experimental schedule applies
to two-pass FP32 copy exchanges on USB4 outside baseline, grouped and
streamed-expert runs. Staged and joint paths keep their existing schedules.
Each common local expert unit posts at most one chunk before launching
compute. Finish precedes the next scheduler boundary. A park drains both
streams and retains the receive rows and cursor in the task. The sum unit
transfers any tail and joins before the existing rank-ordered combine.
Transport completion can still block. Native two-rank identity, cancellation,
decode interleaving and timing checks remain pending.
