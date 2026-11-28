# Device engine (pair)

ERNIE 5.5 Flash Preview runs on the two Strix Halo nodes as a layer pair: rank 0
owns the embedding and layers [0,22), rank 1 owns layers [22,43) and the head
(final hyper-connection, final RMS, MultiMax, BF16 vocabulary projection). The
seam is four FP32 residual streams per row (65,536 B) over the shared pair link.
The tier is EXACT: every operator is a shared family binding and the ids are
compared with the host reference in declared order.

## One session protocol, two entries

`include/strix/ernie/pair_session.hpp` holds the pair session protocol once. The
native rank (`strix-ernie-rank`) and the shared server (`strix-serve`) run the
same `lead_generate` / `follow` loops over the same device class
(`src/ernie/hip/rank_device.hpp`) and read `--rank`, `--model`, `--port` and
`--ctx` through the same parser and resolver (`take_pair_option`,
`resolve_settings`). There is no second defaults branch.

A request opens with a header marked as a pipelined prompt (prompt length, window
rows, request ordinal, sampling flag) and the prompt ids. Both ranks then run the
prompt through the shared layer pipeline (`strix/pair/layer_pipeline.hpp`): windows
in prompt order, rank 1 runs window w while rank 0 runs window w + 1, and the
residual rows of a window cross over one `pair::Pipe` on the same link. Each later
token is one step: a header of one row and its stream row. After the prompt and
after every step the follower answers the greedy id (first maximum). A request that samples also receives the vocabulary row, in 64 KiB
frames, and the lead decides the token with the shared sampler
(`strix/serve/job_sampling.hpp`); temperature 0 never leaves the follower's id.
A request ends with a header of zero rows. Every request starts at position 0
on both ranks (attention caches restart); nothing is carried between requests.

## Serving

Start both ranks together (each loads its checkpoint copy, then the pair link
opens; `ERNIE_TRANSPORT=usb4auto|tcp`, `ERNIE_PEER` on rank 1 for tcp):

```sh
strix-serve --model ernie-5.5-flash-preview -- --rank 1 --model RANK1_COPY_DIR
strix-serve --model ernie-5.5-flash-preview -- --rank 0 --model RANK0_COPY_DIR \
  [--tokenizer PATH] [--ctx N] [--prefill-window ROWS] [--max-tokens N] [--model-id NAME]
```

Rank 0 binds the HTTP listener; rank 1 takes the follower role of the shared
shell and serves no HTTP. `--print-effective-config` prints each value with its
origin and the context limits. The chat route uses the ERNIE chat template and
output parser (`strix/serve/ernie_chat.hpp`); `/v1/completions` takes a
token-id prompt and `return_token_ids` for exactness checks.

## Limits (labelled)

| Limit | Value | Note |
| --- | ---: | --- |
| Positions per request | `--ctx`, default 16,384 | both ranks size their attention caches by it at load; at most 1,048,576 (the model maximum) |
| Rows in one prompt window | `--prefill-window`, default 2,048 | a multiple of 128 (the attention sub-piece), at most 8,192; the head runs on the last row of the last window only |

A prompt of `--ctx` tokens or more is refused as `context`, and a reply is cut at
the limit. The high-compression attention pools groups of 128 positions on the
device and the MLA layers select 2,048 rows below a window of 128 on the device,
so neither cache bounds the context any more.

## Routed experts in SP2

The standalone rank accepts a complete checked expert sidecar with `--profile turbo --expert-pack FILE`.
Both ranks need the same sidecar and the full checkpoint named by `--model`.
The sidecar replaces the three routed projections of each target expert. The shared expert and drafter
use their checkpoint weights. EXACT and FAST select the checkpoint expert format. FAST qualification
requires gate v2 and a measured improvement for the intended workload.

```sh
strix-lowbit-pack-plan --model-description examples/ernie-pack-description.json \
  --cold sp2 --budget-gib 108 --reserve-gib 15 > ernie-sp2.tsv
strix-lowbit-calib-pack --model MODEL_DIR --plan ernie-sp2.tsv --technique rtn --table fixed \
  --checked-role routed_expert --threads 8 --out ernie-sp2.pack
strix-pack verify --model MODEL_DIR --pack ernie-sp2.pack
```

The SP2 file has 576 payload bytes per 2,048-weight row. The resident row has 580 bytes, or 2.265625
bits per weight including the scale and row metadata. The model has 64,512 routed matrices and an estimated
92.0 GiB of total resident weight payload with SP2. Budget separately for the fixed workspace, KV, allocation
overhead and process memory. The compact rows use the shared slot and expert-major sweeps. Large-prompt
performance and model fidelity of the SP2 route await qualification.

## Measured receipts

Pair decode, four fixed chats of 35 to 56 prompt rows, 16 generated ids each:

| Binary | Decode tok/s | Note |
| --- | ---: | --- |
| `29af8b7ee` | 6.73 to 6.76 | before the parallel norms |
| `a5d704d04` integrated build | 12.88 to 13.03 | chats 1 to 3; chat 0 measured 6.74 and includes the first-chat warm-up |

Time to first token 972 to 1,368 ms for 35 to 56 prompt rows. Load 78 to 84 s
per rank. Ids 16 of 16 equal to the host declared-order goldens on the four
fixed chats.

A served receipt (the same chats through `/v1/completions`) is pending.
