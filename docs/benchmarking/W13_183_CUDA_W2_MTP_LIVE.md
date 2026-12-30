# W13-183 | CUDA Nano W2 pairs | 2026-12-30

**Stop at the AR gate.** W2 pairs lost 2.46% against live AR. The required +4% was 308.24 tok/s. All 256 token IDs matched position by position.

| C=1 turbo AR | Decode tok/s | Loaded GiB | VRAM GiB |
|---|---:|---:|---:|
| STRIX_NANO_W2_PAIR_SPARSE=0 | 296.38 | 48.31 | 57.79 |
| STRIX_NANO_W2_PAIR_SPARSE=1 | 289.08 | 70.62 | 80.11 |

The additional 22.31 GiB is consistent with dual layout. This single A/B measures the switch end to end. It does not isolate kernel time or establish MTP performance.

At 2f3ed9aac09, nano_w2_pair_sparse_bind.hpp:53 requires replacement for multiple rows. gguf_nano_adapter.cuh:19594 disables deferred replacement on CUDA, leaving down.dev present. The check at 6099 therefore rejects two rows and the dedup path at 16190 falls back to dense down. Per audit #2, no dispatch change or MTP runs followed the failed gate. W13-179's 339.70 tok/s is historical only.

## Reproduction

W13-179 Release sm_120a binary at the same revision, local RTX PRO 6000 GPU 0 only, CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=0. Both starts had 96,526 MiB free and 0% utilization. One fresh process per mode, Nano 95B A7B Preview UD-Q8_K_XL, nano_fresh3_v2_ids.txt (8,758 IDs), ctx 10240, graph and split KV on, copy ngram off, target only. Decode times 255 tokens after the first prediction.

Evidence in D:\tmp\wave13-logs\W13_183 includes run.ps1, gpu.log, ar.log, sparse.log, check.py and parity.txt. Both space-separated ID sequences hash to SHA-256 173958f4480ded79c527fc63402f8fa3bcd6c92524915626269cc6cc3cd8d8ac.

Layering passed with zero differences. Env census passed with zero raw switches. Git diff whitespace checks passed.
