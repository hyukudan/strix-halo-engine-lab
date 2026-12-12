# Devices: declare a known card or a cluster in one line

[Español](devices.es.md)

Every GPU binary binds its card through the device declaration (`strix-devices-v1`, see
[deployment.md](deployment.md)). A device entry can name a **known device model**; every route then sizes itself to
that model: how much memory it plans for, which weights stay in VRAM, which go to pinned host memory or are read from
the model file, how many positions and session slots fit, and the minimum it needs when nothing fits.

## One line

On the command line of any route:

```
--device-profile rtx-5090-32
```

(or `STRIX_DEVICE_PROFILE=rtx-5090-32`). In the declaration file:

```toml
schema = "strix-devices-v1"

[devices.main]
uuid = "GPU-..."              # the card's identity, as before
profile = "rtx-5090-32"       # vendor comes from the profile
roles = ["replica"]

[devices.host]
kind = "cpu"
memory_gib = 64               # host RAM the routes may plan for (optional)
```

Any profile value can be overridden in the entry: `memory_gib = 30` (a smaller budget), `bandwidth_gbytes_ps`,
`units`. `profile = "custom"` takes every value from the entry (`memory_gib` required).

The HIP resident core offers FP16 group-scaled arithmetic as an explicit form. The default is the FP32 sweep.
The device declaration only schedules work after a caller selects the FP16 form.

A GPU entry may also state the switch points of the low-bit (q4_g64 / q6_g64) resident projection routes measured on
that device: `lowbit_rows = { small_rows = 64, wide_panels = 64 }` (the values measured on a Strix Halo, gfx1151 with
40 CUs, by the no-model fixture `strix-hip-dense-lowbit-bench`). Launches of at most `small_rows` rows then run the
small-M schedule, and small-M launches of at least `wide_panels` 64-column panels run 17 to 32 rows as one 32-row
block. The two group-scale tiles compute the same bits. Selecting `strix-halo-128` on a matching gfx1151 device
supplies these points for group-scaled q4_g64 / q6_g64 launches. An explicit `lowbit_rows` in the device entry takes
precedence. With neither source, the group-scale form uses the 128-row tile for every launch.

A **cluster of identical cards** is one entry without an identity:

```toml
[devices.pair]
profile = "rtx-5090-32"
count = 2
interconnect = "pcie5x16"     # pcie5x16, pcie4x16, pcie4x4, oculink4x4, usb4, 1gbe ... 100gbe
roles = ["replica"]
```

Such an entry is *planned*: the planner sizes it and predicts its decode rate; the gate never binds it (each card a
process runs on is still declared with its own identity). No catalogue card has NVLink, so `nvlink` is refused.

## Generic HIP admission

Use `--device-profile generic-hip` (or `STRIX_DEVICE_PROFILE=generic-hip`) to opt in to
running on the only visible AMD GPU without a declaration when its runtime properties
satisfy the wave32 contract. This setting supplies no memory cap, link rate, or measured
schedule. The device receipt names the unmeasured physical profile when the device
matches one, or the generic fallback if the properties do not match a catalogue row.
Physical matching uses architecture, compute units and integration as reported by the
runtime. Product names are only retained in legacy qualification receipt keys.

Kernels still check the instruction and fragment layout they require. The wave32
contract alone does not enable an RDNA3/RDNA3.5 WMMA kernel on RDNA4 or a wave32 kernel
on CDNA. Select a declaration for multiple GPUs or an explicitly provisioned role.
The HIP binder requires the selected card at local ordinal zero; use
`HIP_VISIBLE_DEVICES` to expose it in that position.

## Which budget wins

One resolver (`include/strix/device/budget.hpp`) serves every route, the CLI and the server alike:

1. the route's own flags (`--vram-total-gib`, `--ram-total-gib` and their environment variables), `none` = no cap;
2. the entry's `memory_gib` (host: the cpu unit's `memory_gib`);
3. the profile's memory;
4. nothing: the route uses what the card has free, as without a profile.

Selecting a profile with `--device-profile` or `STRIX_DEVICE_PROFILE` preserves an explicit `memory_gib`.
An explicit budget above the visible total is refused at start. A smaller budget leaves only the bytes
remaining after current usage. A missing free-memory observation stays unknown. The device receipt line and
`/api/status` show `profile=` and the budget only when one is declared.

| Route | What the budget sizes |
|---|---|
| DeepSeek V4.1 Flash, standalone RTX | whole-device caps of the tier planner: arena in VRAM, pinned host tier, the rest from the file |
| GLM-5.3 Flash, RTX producer | the same caps (`--device-profile` on the producer) |
| Qwen, RTX serve | weights stay in VRAM: refuses before the load when they do not fit; session slots from the budget |
| HIP routes planned by `--deploy-check` (DeepSeek serve, MiniMax, Gemma 4) | the device facts the deployment plan reads |

## Catalogue

Vendor public specifications unless the `measured` column lists the field. Peaks are dense TFLOPS / TOPS (FP16 and
FP8 at the FP16-accumulate rate; GeForce cards run BF16 at half that rate); 0 = no tensor path or not stated. Memory
for NVIDIA cards is the total the runtime reports. The build embeds the profiles from
[data/devices/profiles.toml](../data/devices/profiles.toml). Run `strix-device-plan --toml` to export
the built-in profiles with the interconnect classes.

Entries marked `unmeasured = true` leave bandwidth, arithmetic rates and schedule tuning unset. They can provide
a default memory capacity with `memory_source = "specified"`. The generic rows with unknown capacity cover 32-CU
Strix Halo, Gorgon (`gfx1152`, `gfx1153`), AMD CDNA (`gfx942`, `gfx950`), Intel Arc Xe2, Apple Silicon and a HIP
catch-all. Supply unknown sizing facts in the device declaration. A catalogue entry alone confers no model or kernel
support.

| profile | arch | memory GiB | GB/s | units | FP32 | FP16 | BF16 | FP8 | FP4 | INT8 | host link | measured |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| rtx-pro-6000-blackwell-96 | sm_120 | 95.59 | 1792 | 188 SM | 125.0 | 500.0 | 500.0 | 1000.0 | 2000.0 | 1000.0 | pcie5x16 | memory_bytes, units |
| rtx-5090-32 | sm_120 | 31.84 | 1792 | 170 SM | 104.8 | 419.0 | 209.5 | 838.0 | 1676.0 | 838.0 | pcie5x16 | - |
| rtx-5080-16 | sm_120 | 15.92 | 960 | 84 SM | 56.3 | 225.1 | 112.6 | 450.2 | 900.5 | 450.2 | pcie5x16 | - |
| rtx-4090-24 | sm_89 | 23.99 | 1008 | 128 SM | 82.6 | 330.3 | 165.2 | 660.6 | 0 | 660.6 | pcie4x16 | - |
| strix-halo-128 | gfx1151 | 117.19 | 243 | 40 CU | 29.7 | 59.4 | 59.4 | 0 | 0 | 59.4 | integrated | memory_bytes, memory_gbytes_ps, units |
| dgx-spark-gb10-128 | sm_121 | 128.00 | 273 | 48 SM | 0 | 125.0 | 125.0 | 250.0 | 500.0 | 250.0 | nvlink-c2c | - |
| rx-9070-xt-16 | gfx1201 | 16.00 | 640 | 64 CU | 48.7 | 195.0 | 195.0 | 389.0 | 0 | 389.0 | pcie5x16 | - |
| gorgon-halo-192 | - | 192.00 (specified) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | integrated | - |

The RTX 5090 has the RTX PRO 6000's SM generation and memory speed with 170 of its 188 SMs: compute-bound phases run
about 10 % slower than on the PRO at equal memory; memory-bound decode at equal residency is close.

### Adding or tuning a profile; unequal pairs

A profile is one `[[profiles]]` row in [data/devices/profiles.toml](../data/devices/profiles.toml) (rebuild to
embed it). On an `unmeasured = true` row, set `memory_bytes` and `memory_source = "specified"` if the vendor
specifies a capacity. Use zero bytes for unknown capacity. For observed capacity, list `memory_bytes` in `measured`.
If you also set `memory_source`, use `"measured"` for that observation.

`gorgon-halo-192` defaults to 192 GiB of total unified memory for planning. Bandwidth and CU count are unmeasured
and remain zero. The runtime architecture ID is unconfirmed, so `arch` is empty and the profile is selected by name.
A profile-only declaration supplies planning facts, including the memory domain and any known architecture.
It cannot bind a GPU. With an identity and role, a 176 GiB observed aperture limits that profile to 176 GiB.
A 160 GiB operator cap with 20 GiB already in use leaves 140 GiB before reserves. Host and GPU availability
constrain the same backing independently.

The automatic UMA prefill policy keeps the Strix Halo host envelope of 120 GiB and checks GTT separately.
A larger declared envelope needs corroborating host, runtime and aperture readings. Native execution still
requires a qualified target and matching wave layout. A capacity declaration grants no kernel qualification.

To tune a rank at runtime, select its profile and set `memory_gib`, `bandwidth_gbytes_ps` or `units` in its device
declaration or topology entry. An explicit `memory_gib` takes precedence over the profile. Use it to declare the
GPU-visible budget when it differs from total unified memory. The effective-config line reports the resolved memory
and its source in the topology. Measure sustained stream-read bandwidth on the device before entering it as
`bandwidth_gbytes_ps` in the declaration or `memory_gbytes_ps` in the catalogue.

The rank split planner (`include/strix/plan/rank_split.hpp`) uses per rank: device memory (resident weights, KV
bytes and serving slots are admitted against it) and memory bandwidth (the layer cut balances the predicted
bandwidth bottleneck among the memory-admitted cuts). Bandwidth predictions require a rate for both ranks. A
Strix Halo 128 + Gorgon Halo 192 pair can use both capacity defaults. Strix Halo supplies 117.19 GiB of observed
GPU-visible memory, and the 192 GiB rank has more room for KV state and resident weights. With equal or incomplete
bandwidth data, the planner keeps the existing cut when it fits. Unequal known bandwidth can move layers toward the
faster rank within the memory limits. This policy applies to layer-cut routes that bind
the shared planner. Tensor and expert splits keep the geometry declared by their model
and exchange contract. See [device profiles and rank splits](engine/topology.md#device-profiles-and-rank-splits).

## Measured plan data

A plan measured on one device enters through the declaration, never the binary. Without an entry, the launcher keeps
its incumbent plan. The bits are the same either way; only the schedule changes. The R1 rows launch
(`moe_core/microscaled_r1.hpp`) reads one table per measured workload. Every key is required, so an entry never covers
a workload that was not measured:

```toml
[r1_rows_tiles.gfx1151-inkling-bank]
arch = "gfx1151"                          # as the runtime reports it, feature suffix removed
multiprocessors = 20                      # as the runtime reports it (HIP counts work-group processors: 20, not 40)
experts = 128
hidden = 2304
intermediate = 1152
top_k = 8
formats = ["nvfp4", "mxfp8"]
cache_mib = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] # tile budget per row count 0 .. 16; 0 keeps the incumbent order
```

This example keeps the incumbent order. Set a nonzero budget only after a checked measurement for the matching
device and workload. To roll back, remove the table.

One R1 rows launch can cover up to 16 routed rows. Batches still use chunks of up to 8 rows by default.
Callers can opt in to wider chunks by supplying the number of activation scratch rows.
The no-model fixture (`tests/moe_core/microscaled_r1_hip.hip`) measures rows 4 and 8 with uniform, skewed and colliding routes.
For rows 9 through 16 it compares one launch with the default chunks and one untiled launch, using uniform
routes throughout and skewed and colliding routes at 12 and 16 rows.

Two tables that cover the same device, bank and a shared format refuse the declaration, so the order of the
entries never decides a budget. The tables belong to the device a start binds: they are published for that runtime
device only after the backend owns it, so a refused start publishes nothing and a start on another device leaves them
unchanged. A later start on the same device publishes its own declaration's tables; one without a declaration clears
them, and that device's next launch takes the incumbent order.

## Planning without a GPU

`strix-device-plan` prints the budget and the memory plan for a profile or a declaration, from a route's needs file
(`strix-route-needs-v1`):

```
strix-device-plan --list
strix-device-plan --profile rtx-5090-32 --needs scripts/bench/rtx/needs/qwen-serve.toml
strix-device-plan --devices scripts/bench/rtx/devices/2x-rtx-5090.toml --needs scripts/bench/rtx/needs/qwen-serve.toml
```

Exit 0 = fits, 3 = refused (the line names the minimum). For `count = N` shapes it adds a bandwidth-model prediction
(each card reads its share of the per-token bytes at the profile's bandwidth times the route's measured efficiency,
spilled bytes cross the host link, plus N-1 hops on the interconnect). It is a prediction: no shape is measured.

Qwen serve (weights resident, measured needs): RTX PRO 6000 fits 3 slots at 34,816 positions; it needs at least
91.24 GiB, so one RTX 5090 or 5080 refuses, and so does 2x RTX 5090 (46.62 GiB per card for an even layer split).

## Emulating a smaller card

On a large card, `--device-profile rtx-5090-32` makes a route plan for 31.84 GiB. The kit
[scripts/bench/rtx/devprof-emulate.sh](../scripts/bench/rtx/devprof-emulate.sh) runs one route command per profile on
one card pinned by UUID and keeps the budget, plan and result lines of each run. Measured with the equivalent
whole-device flags on one RTX PRO 6000 (24 GiB VRAM + 32 GiB RAM): DeepSeek V4.1 Flash standalone 6.55 tok/s
(6.75 with DSpark), GLM-5.3 Flash decode 0.67 tok/s warm; most experts are read from disk at that budget
([discrete-gpu.md](discrete-gpu.md)).
