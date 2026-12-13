# Node topology declaration

*[Español](topology.es.md)*

A multi-node run is described the same way a device is: declared in a file or discovered, resolved by one shared
function, printed in the effective configuration, and never assumed by a model. The device declaration
(`strix-devices-v1`, [deployment](../deployment.md)) says which GPUs a machine may use; the topology
(`strix-topology-v1`, `include/strix/device/topology.hpp`) says which nodes take part in one run, how much each can
hold and how fast it is, and what joins them. One single node and today's two-node pair are just two instances.

## The file

One file describes the whole cluster and is identical on every node. One node entry is one rank, that is one GPU
process; a machine with two GPUs is two entries with the same `host`, joined by a PCIe link.

```toml
schema = "strix-topology-v1"
name = "two-node-usb4"                 # optional, display only

[nodes.a]                              # the table key is the node id
rank = 0                               # ranks are 0..N-1, unique, contiguous
host = "node-a"                        # optional: matched against this machine's host name
profile = "strix-halo-128"             # a device model of the catalogue (strix-device-plan --list), or "custom"
memory_gib = 124                       # optional usable device memory for placement
units = 40                             # optional CU / SM count
roles = ["prefill", "decode"]          # optional; absent = every multi-node role

[nodes.b]
rank = 1
profile = "strix-halo-128"

[links.ab]
between = ["a", "b"]
class = "usb4"                         # same classes as the device declaration
port = "usb4-0"                        # optional shared resource; two links between the same nodes need two ports
```

Optionally supply `bandwidth_gbytes_ps` and `fp16_tflops` per node and
`gbps_measured` and `rtt_us_measured` per link when placement has those facts.

A node may differ from the others in every fact: memory, memory rate, compute and links. Each value is printed with
where it came from: `declared`, `profile`, `observed` (discovery), `legacy` or `unknown`. Unknown is not a guess:
a planner that needs it refuses with the reason.

Refused with the key named: an unknown key, profile, class or role; a rank missing, repeated or out of range; a
`custom` profile without `memory_gib`; a link with one end, to an unknown node or to itself; two links between the
same nodes on the same port; a node no link reaches.

## Which node is this process

`--node ID` > `STRIX_NODE` > the legacy `--rank R` (it must name a declared rank) > the node whose `host` is this
machine's host name > the only node. Anything else refuses the start: "cannot tell which node this process is".
`--topology FILE` > `STRIX_TOPOLOGY` selects the file; `take_topology_command_line` removes both new flags from the
argument vector so any binary accepts them, like `--devices`.

## Without a file (backward compatibility)

- `--rank R` with a pair transport (`usb4auto`, `usb4-auto`, `usb4gpu`, `usb4-gpu`, `usb4:...`, `tcp-*`) resolves to
  the shape every pair route assumes today: two nodes, rank R local, one link of class `usb4` (or unknown rate for
  tcp), `source=legacy`. Nothing about placement changes: routes keep their own split until they read the topology.
- No rank and no file is one node (`source=single`).

## Discovery

`observe(topology, rank, ObservedNode)` validates the vendor, architecture and memory counters
before changing the rank. A profile can describe more installed UMA than the runtime exposes.
An explicit `memory_gib` above the visible total is refused.

For each observed rank, placement uses `max(0, limit - (visible - free))`, where the limit is
the smaller of the visible total and any applicable cap. A zero result means the rank is full.
The memory budget includes `available_device_bytes` only when the rank reports free memory.
Without that reading the plan has only a capacity ceiling. `deploy::bind_topology` applies
the same calculation to a copy of the rank-ordered inventory. Inspection and peer exchange
keep the existing wire format. Deployment reserves its workload margin after this step.

## Parallel links

The host planners model distinct ports between the same two ranks as one striped hop.
They sum payload rates, use the longest round trip and retain the largest rate uncertainty.
An unknown rate or round trip leaves that cost unknown. Partition search takes the slowest
aggregate hop and accounts for ports shared with other hops. Deployment charges each active
port for the duration of a striped transfer and lists every participating edge.

The aggregate rate is a prediction. A transport still needs its own support for striping
and a concurrent measurement before claiming that rate on a running pair.

## Printing and consumers

`topology_line()` prints one line beside the `device:` receipt:

```text
topology: source=two.toml name=two-node-usb4 ranks=2 local=1(b) uniform=yes nodes=a[r0 host=node-a strix-halo-128
gfx1151 124GiB(declared)],b[...] links=ab[a-b usb4
port=link-ab] id=...
```

`topology_json()` is the `strix-topology-v1` object for effective-config JSON; `topology_id` hashes the cluster
without the local rank, so every node of one run prints the same id. `to_declaration()` gives the same nodes and
links as a device declaration, so the shared link graph and route planner (`include/strix/deploy/link.hpp`,
`route.hpp`) read the cluster with the one link model of `include/strix/device/link_class.hpp`.

The topology carries no model knowledge and makes no placement decision. The shared planner turns
(topology, model cost table, tier) into a plan. Family routes that still assume two equal ranks keep doing so until
each one reads the topology; today's two-node result is the invariant of every such change.

Tests: `tests/device_topology_tests.cpp` (1, 2 equal, 2 unequal, 3 and 4 nodes, invalid files, legacy shape,
identity, discovery, the link-graph bridge), target `strix-device-topology-tests`.

## N-node partition forms

The shared host planner in `include/strix/pair/partition.hpp` takes a model
`partition::Spec`, the cluster's ranks and link graph, and a query for prefill or
decode. It returns layer ranges and sharing groups, join and transfer costs,
head and drafter placement, and sequence state ownership. The planner uses the
shared `split_plan.hpp` cost model and can price mesh, ring and line links.

| Form | Work and state |
|---|---|
| `single` | One rank runs the pass. It can receive state from a distributed prefill. |
| `replica` | Each rank holds a complete model and serves independent requests. |
| `layers` | Contiguous layer ranges form a pipeline. Residual rows cross cuts and layer owners can retain state for decode. |
| `rotated` | Ready decode cohorts rotate through the layer stages, with state held by the layer owners. |
| `tensor` | Ranks share the work within each layer and join partial outputs. |
| `grouped` | A pipeline of rank groups partitions layers between groups and divides each group's layers internally. |
| `rows` | A speculative decode window is split by position across ranks with whole-model replicas. Earlier positions send new KV to later positions. |

These are planner forms. The separate `[multi_device]` policy controls launcher
selection and `executed_by` reports whether that launcher has an executor. Inspect
the decision before starting a model. Each new form requires a bound transport,
collectives and state hand-off for the selected route. Existing two-rank reference
orders and the `reference` wire preserve their established contracts. A reduction
with a different fold order needs its own numerical identity. Host tests check the
N-rank predictions and two-rank compatibility (`strix-pair-partition-tests`).
[Model placement policy](adding-a-model.md)

## Bound today

- Device gate: every HIP binary's `bind_hip_main` takes `--topology FILE` / `--node ID` and prints `topology:` beside
  `device:` when a file is declared (or a legacy `--rank R` is on the command line). A declared file that cannot place
  this process stops the start with the reason.
- Pair routes (Qwen, Gemma 4; `include/strix/pair/link_flags.hpp`): with a file, the rank, the peer host and the
  transport that the flags leave open come from it (Ethernet classes -> `tcp`, `usb4` classes -> the family default,
  PCIe/OCuLink refused); explicit `--rank/--peer/--transport` still win. The pair route has two ranks: a file with
  another node count is refused with the reason. Without a file the legacy flags behave exactly as before.
- Qwen `--print-effective-config` carries the `"topology"` member when the process resolved one.
- `link_class.hpp` owns rates and named protocol calibrations. A declared measurement
  takes precedence over a class calibration, which takes precedence over the nominal class rate.
- One placement planner for layer chains (`include/strix/pair/chain.hpp`), bound to the declaration by
  `include/strix/pair/chain_topology.hpp`: ranks in rank order on a line, memory per node, prefill rate scaled by each
  node's `fp16_tflops` over the fastest one, line links at the declared rate. With every node's memory declared, a
  layer-owned pipeline (stages keep their layers' state for decode) only accepts plans whose stages fit, so a smaller
  node gets fewer layers instead of a failed start. Bound by the Qwen dense pair route (any number of ranks).
- Stage balance over N ranks (`include/strix/pair/balance.hpp` `balance_chain`, one cost vector per rank); the
  two-rank `balance_split` is its N = 2 form with the same cut bit for bit. With measured layer costs, the Qwen
  MoE pair planner applies the declared rank speeds (`stage_cost_scale`) to both pinned and automatic cuts.
  It prices the single-device alternative with both stages on rank 0. Equal or undeclared nodes scale by 1.0.
- Host collectives over N ranks (`include/strix/dist/mesh.hpp`: ordered all-gather / all-reduce over pairwise
  exchanges) and the deploy facts exchange over N (`exchange_facts`; `exchange_pair_facts` is its N = 2 form, same
  wire record).

## Device profiles and rank splits

`strix-halo-128` describes 128 GiB installed and records an observed GPU-visible memory
budget and measured streaming read bandwidth. `gorgon-halo-192` supplies an installed
capacity of 192 GiB for planning. Use `memory_gib` to cap a rank independently. Supply measured
bandwidth to plan an asymmetric bandwidth cut. The Gorgon profile's bandwidth and runtime
architecture ID are unconfirmed.
[Device profile data](../../data/devices/profiles.toml).

The shared rank splitter first checks legal contiguous cuts against each rank's
memory budget, including resident weights, KV and serving slots where the adapter
supplies those costs. With bandwidth measured on both ranks, it minimizes the
estimated time of the slower stage. With equal or incomplete bandwidth data it
prefers the existing cut if it fits. Explicit cuts and fixed packed layouts retain
their own validation. The placement estimate is a planning input. End-to-end route
admission also accounts for link transfer, hand-off and decode cost.

Automatic multi-device admission compares the candidate cost plus its uncertainty
with the cost of the same workload on the fastest admissible single device.
Any strictly positive advantage clears this comparison. The topology partition
planner carries the declared link rate's uncertainty into its exchange estimate.

The Qwen dense pipeline, Hy4 unequal-rank layer placement and ERNIE pair planning
bind the shared cut policy with family state and residency costs. DeepSeek, GLM
and MiniMax use the shared subdivision for existing fixed expert layouts. Variable
expert widths require compatible packed images, kernels and reduction identities.
[Rank split contract](../../include/strix/plan/rank_split.hpp) ·
[Pair prefill](prefill/pair-prefill.md#layer-split-prefill-before-tensor-parallel-decode).

Tests: `tests/device_topology_bindings_tests.cpp`, target `strix-device-topology-bindings-tests`;
`tests/pair_topology_plan_tests.cpp`, target `strix-pair-topology-plan-tests` (1-4 ranks, unequal memory, a slow rank,
a slow link, the lab plan unchanged).
