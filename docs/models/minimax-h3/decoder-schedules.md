# H3 decoder and conditioning schedules

These are EXACT candidates within a fixed numerical identity. Native byte
comparisons and complete workload timings are pending. Keep the existing
arithmetic and serving defaults during qualification. Restart the process
between arms. Each flag below defaults to `0` and accepts `1` for the candidate.

## Text and reference images

| Flag | Work scheduled differently |
|---|---|
| `STRIX_H3_TE_UPLOAD_BATCH` | Read a layer into a bounded pinned buffer, bind its views to one allocation and publish after the upload events complete. |
| `STRIX_H3_TE_EXPAND_TILED` | Transpose 16 rows of encoded blocks in LDS and write successive 16-byte vectors of the expanded panel. |
| `STRIX_H3_TE_GEMM_PIPE` | Use XOR addressing in LDS and read two input fragments before issuing their WMMA operations. |
| `STRIX_H3_TE_VISION_GROUP` | Share a K/V tile across four query waves of noncausal vision attention. Each wave retains the same key order and softmax boundaries. |

Both expansion schedules decode the high nibble first and preserve the sign
of zero and every raw scale encoding. The pack digest and tensor checks still
apply. The image runner uses the tags from the same layout that produced the
hidden rows. The clip resume key includes the selected text identity.

Keep the text and vision split choices fixed for each comparison. Compare all
hidden rows, tags, merged vision rows and intermediate vision features.
Include a last partial query group and both split and single-term tests.

## Whole-clip video

The explicit `--fast-vae` route uses the distilled 24-layer decoder on rank
zero in either topology. The 36-layer decoder retains its own identity.

| Flag | Scope |
|---|---|
| `STRIX_H3_VAE_GROUP_ROWS` | For eligible tiled matrix products above 4096 rows, visit four adjacent output tiles across each of eight row tiles per group. The K loop and epilogue stay fixed. |
| `STRIX_H3_VAE_UPLOAD_BATCH` | Submit one converted block at a time with at most two pending host images. |
| `STRIX_H3_VAE_ALIAS` | Reuse seven padded hidden planes in stream order. The packed projection remains live until separate Q, K and V are written. |
| `STRIX_H3_VAE_DEVICE_FINALIZE` | Undo patch packing on device, omit the first three frames of each block and apply the original scale, offset and clamp. The clip writer downloads interleaved RGB24 with truncation. The planar API returns FP32. |

The checkpoint reader pairs the gate and up rows during conversion for fused
SwiGLU. The scalar FP32-to-half rounding rule is unchanged. Set
`STRIX_H3_VAE_WORKERS=1` for serial conversion and reference rows. Unset or
zero uses the host concurrency hint. Positive requests are capped at that
hint, including the caller. The persistent pool is shared across calls.

Compare every planar float and RGB byte, including the final partial temporal
block. Exercise the multi-block shifted attention windows and a shape large
enough to select the grouped walk. Include the 36-layer byte regression.

## Single images

The image runner validates the full decoder inventory on opening the VAE.
Reference encoding shares this inventory and releases its encoder before
sampling. An external tile decoder can run without loading the host transformer.

| Selection | Arithmetic |
|---|---|
| `--vae-fp32-host` (default) | Borrow FP32 weights directly. Parallelize independent rows and keep the eight partial sums, pair tree and double attention reductions. |
| `--vae-fp32-gpu` | Run the same eight uncontracted FP32 product chains in the shared GPU row kernel. Host code retains bias, normalization, attention, activations and tile assembly. |
| `--fast-vae-fp16` | Select the separate FAST identity for reference moments and decoder calls. Posterior and post-quantization remain FP32. |

Select one path. Both sequence ranks must agree. For a fixed normalized
latent run the same HIP build twice, then compare the complete pixel files.

For `--fast-vae-fp16`, `STRIX_H3_VAE_BATCH_TILES` (1..16, default `1`) sets the
async ring depth of the tile download pipeline without changing per-tile
kernels or output bits. Unset defers to `STRIX_H3_VAE_PIPELINED=1` (depth `2`);
explicit `1` disables the async ring. All 16 single-frame image projection
slots fit inside the existing `proj_out` buffer (zero extra device GTT; ~396 KiB
pinned host staging per slot).

```sh
for side in host gpu; do
    strix-h3-image --model MODEL_DIR --vae IMAGE_VAE --width 1024 --height 1024 \
      --decode-latent INPUT.latent.f32 --vae-fp32-"$side" --output "$side.png"
done
cmp host.png.rgb.f32 gpu.png.rgb.f32
cmp host.png gpu.png
```

Exercise both decoder widths and rectangular overlapping tiles. On full
generation and edits, also compare normalized latent bytes. Qualify the FAST
image path independently against its own rollback before any fidelity study.

## Experimental image schedules

Each switch defaults to 0. Set one to 1 before startup and restart with 0 to restore the incumbent.
These are candidates for bitwise comparison. Device identity and performance remain unqualified.

- `STRIX_H3_DEVICE_EULER` keeps the six-step FP32 image carry in patch order on HIP and CUDA.
  The single-device text-to-image path reports `device_euler` instead of intermediate host hashes.
  HIP reference images, distributed forwards and receipt dumps retain host sampling.
  The DiT still performs its existing admission and telemetry synchronizations.
- `STRIX_H3_DIRECT_VT=1` opts into experimental HIP DiT quantized QKV stores directly
  into padded Vᵀ. Q and K retain their packed stride. Turbo, dense weights and the refiner
  retain packed V. Default off pending device identity and timing checks.
- `STRIX_H3_FUSE_RESIDUAL=1` opts into the fused BF16 gated-residual epilogue for quantized
  H3 DiT output and FC2 projections on HIP (`strix-h3-image`, single-node `strix-h3-clip`)
  and CUDA (`strix-h3-image-cuda`). Turbo/LoRA bypass, inspection taps, profiling, dense
  weights and two-node distributed runs retain the separate gated-residual kernel. Default
  off pending device identity and timing checks.
- `STRIX_H3_V_TILE64` transposes packed HIP V in 64-row tiles instead of 128, preserving the
  pitched output and caller-owned zero padding. This also applies to the text refiner.
- `STRIX_H3_TE_EXPAND_JIT` expands HIP text weights on the compute stream immediately before
  QKV, output, gate/up and down GEMMs. The expansion-only benchmark retains layer order.

## Experimental HIP image graph replay

`STRIX_H3_GRAPH_REPLAY=1` opts into capture of a prepared dense image DiT stack
with resident GEMM and flash attention. The default is off. Mutable inputs are
uploaded before the stack and telemetry is read afterwards. Sparse routing,
FBC, Turbo, taps and host fallback operators stay eager. A changed allocation
or stack signature requires fresh capture. Native identity and timing are pending.
