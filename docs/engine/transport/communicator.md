# Two-rank communicator

Status: first layer of the distributed runtime. `include/strix/dist/communicator.hpp`, portable host
transport in `src/dist_host_transport.cpp` (library `strix_dist_host`, linked by `strix_dist`),
the probe `strix-dist-tcp-probe` and the two-rank fixtures in `tests/hip_ds41_formats_tests.hip`.

## Pieces

Production app transport setup is shared in
[`dist/open_transport.hpp`](../../../include/strix/dist/open_transport.hpp), with
an explicit per-app spelling policy and a host-only parser test. It always opens
host control first; `usb4gpu` adds a device exchange for the existing size router,
with negotiated host-only fallback. Qwen pair seam payloads and MiniMax serve now
default to this routed setup; small control stays on host. MiniMax rank keeps its
measured XFER/PFX host modules between complete communicator exchanges. See the
[routing decision and pending native gates](../../coord/transport-routing.md).

- **`Transport`**: moves whole messages between the two ranks, in order. Backends:
  - `memory_pair()`: both ranks in one process (the emulated two-node setup: two host threads, one GPU, one
    stream per rank);
  - `tcp_listen` / `tcp_connect`: one TCP connection with `TCP_NODELAY`, bounded waits, for bring-up and
    debugging between hosts; a persistent sender thread does the send half of an exchange;
  - `rdma_listen` / `rdma_connect`: the RoCE v2 host transport, one reliable-connected queue pair per rank for
    hosts linked by RDMA-capable NICs; a TCP socket stays open beside it for control and liveness (see
    *RoCE v2 RDMA host transport*);
  - `usb4_host(devices, weights)`: the host path of USB4 streams. The message is split over the listed streams
    (in the same order on both ranks) at 64-byte boundaries, in proportion to integer weights (equal by default),
    so the trailer travels in the last part; each stream has a persistent thread that writes its part and then
    reads the peer's part;
  - `usb4_host_auto(options, &topology)`: the same transport over every live stream, found and paired at startup
    (see *Automatic USB4 pairing*). This is the entry point for runs; the explicit list is for bring-up.
  Each stream has a persistent writer and a persistent reader, so a stream's part is written and read at the
  same time: messages of any size go through (the first version wrote a whole part before reading, and two
  ranks doing that deadlocked once a part exceeded what the two rings buffer, about 8 MB: a 42 MB message on
  four streams). Messages shorter than `min_part_bytes` per stream use fewer streams; the striping order takes
  the first stream of every cable, then the second, so a short message still spreads over the cables.
- **Failures**: every transfer waits in `poll()` slices with a progress deadline (`io_timeout`, 120 s by
  default, `$STRIX_DIST_USB4_TIMEOUT_MS`) and an abort flag. The first failing stream (ENODEV after an unplug,
  ETIMEDOUT from the driver, the peer's CLOSE, the deadline) is reported as the cause, the other transfers stop,
  every stream is closed (the peer reads CLOSE on its live streams and fails at once instead of waiting) and the
  transport refuses later calls. `strix-dist-transport-tests` checks this over Unix socket pairs: 42 MB
  exchanges, a peer that dies mid-exchange (reported in ~50 ms), a silent peer (the deadline).
  `$STRIX_DIST_USB4_TIMEOUT_MS` also bounds the pairing and startup/recalibration probe transfers: each transfer
  re-arms a no-progress deadline, so a peer that stalls or died fails the probe with an error instead of hanging.
  The override is a millisecond timeout; unset or empty uses the caller’s fallback (120000 ms in the communicator,
  with launchers able to supply their own default). `DirectTransport` declares the device-buffer path
  (registered windows, submit, repost, completion by sequence).
- **`Transport::exchange(out, in)`**: both ranks send and receive at once; backends use persistent threads, never a
  thread per call.
- **Message format**: the payload, then a 64-byte trailer (`magic, epoch, plan, sequence, request, bytes, rank,
  tag, layer, crc32`). The trailer is the last thing on the wire, so its sequence number marks the payload before it
  as complete; the receiver checks every field and the CRC-32 of the payload. Sizes are never sent: both ranks
  derive them from shared data (rows, routes, plan).
- **`Communicator::exchange(stream, local, remote, bytes, tag)`**: copies the device buffer to pinned memory after
  its producer, waits for the copy on the CPU, sends it with its trailer while receiving the peer's message,
  checks the peer's trailer and CRC, and enqueues the copy of the payload into the device buffer `remote`. Both
  ranks call the same collectives in the same order.
- **`start(stream, local, bytes, tag)` / `finish(stream, remote)`**: the same exchange in two halves. `start`
  enqueues the copy out and returns; the communicator's progress thread waits for the copy on the CPU, then
  sends and receives. Work enqueued between the two calls runs on the GPU while the message travels. `finish`
  waits for the progress thread, checks the peer's message and enqueues the copy in. `exchange` is `start`
  followed by `finish`.

## Synchronization contract

Bytes of a device buffer leave only after the work producing them is complete as seen by the CPU, and a receive
buffer is reused only after the work reading it is complete as seen by the CPU. No backend may rely on implicit
device fences: work submitted through HIP user queues publishes none to other DMA engines. The host-staged
backends satisfy this with the stream synchronization at the start of `exchange` and the synchronous copy back;
a device-buffer backend must check producer and consumer completion on the CPU before `submit` and `repost`.

## RoCE v2 RDMA host transport

`src/dist_rdma.cpp` implements `rdma_listen(port, timeout)` / `rdma_connect(host, port, timeout)`, a host
transport for two hosts linked by RoCE v2 NICs. Pair binaries open it with the same `--transport` spellings as
TCP: `rdma-listen:PORT` on one rank and `rdma-connect:HOST:PORT` on the other, where `HOST` is the peer's address
on the RDMA-capable link. `strix-dist-tcp-probe rdma-listen PORT` / `rdma-connect HOST PORT` measures it the same
way as the other backends.

- **Wire protocol**: each message is one RDMA WRITE WITH IMMEDIATE; the immediate carries the message sequence
  in its low 30 bits and the path in its top two (bit 31 = the registered big slot, bit 30 = zero-copy, neither = a
  window slot). The big path
  copies the message into a registered send slot and posts to the peer's registered receive slot; the receiver
  copies it out and answers with a one-byte SEND; the sender reuses its slot only after that acknowledgement, so
  at most one message is in flight per direction on this path. Every completion drained from the receive queue
  goes through one dispatcher, whichever wait drained it: it re-posts one receive token, checks the sequence
  against the rank's own 64-bit count — always on, so a violation fails by name — and queues the arrival; a
  message that arrives while the rank waits for something else is never lost. The 64-byte trailer and its CRC
  are unchanged.
- **Message window**: exchange messages of at most one window slot skip the acknowledgement: a per-direction
  bank of `STRIX_RDMA_WINDOW_SLOTS` slots of `STRIX_RDMA_WINDOW_MIB` MiB each is registered alongside the big
  slots, the write is posted from the calling thread (no worker handoff), and the TX slot is reused only after
  the send completion of the message N slots back (the reuse guard). Correctness rests on the synchronous
  exchange contract plus the always-on sequence check; the receive-token pool is a constant 16, many times the
  in-flight bound. `STRIX_RDMA_WINDOW_MIB=0` disables the window: every message then takes the big path exactly
  as version 1. `send()` never takes the window (its contract is full synchronous completion), and an oversized
  exchange message stays on the big path at every size. Env can differ per rank, so the handshake checks the
  window configuration and a mismatch fails at open by name. Memory: slots × size × 2 directions (32 MiB at the
  defaults).
- **Zero-copy registered regions** (`STRIX_RDMA_DIRECT`, default on): a caller that registers its staging
  (`Transport::register_direct`, collective: both ranks agree or both decline, with one receipt line) has its
  messages written by the NIC straight from the sender's buffer into the receiver's, at the same offset, without
  the window/big-path copies. A message goes zero-copy only with the peer's grant for it: an 8-byte inline RDMA
  write into this rank's grant word, ordered ahead of the peer's later data on the same queue pair; the receiver
  grants only buffers it knows are free. Without the grant (after `STRIX_RDMA_DIRECT_WAIT_US`) the message takes
  the window or big path, never an error. Immediate bit 30 marks a zero-copy write (30 sequence bits remain; the
  always-on check compares them modulo 2^30). Messages under `STRIX_RDMA_DIRECT_MIN_BYTES` stay on the ordinary
  path on both ranks. The registered regions come from engine-owned anonymous pages (`host_pin::allocate_io`):
  with `HSA_USERPTR_FOR_PAGED_MEM=0` the runtime's driver pages cannot be pinned by the NIC (`EFAULT`), nor
  exported as dma-buf. Users:
  - the communicator's host path (`send_host_` / `receive_host_`): registered at the first host-path exchange;
    the grant is the exchange's own number (the receive buffer is free then), and the sender waits for its own send
    completion before returning (one send buffer, rewritten by every exchange);
  - the DS41 decode Channel (`ChannelOptions::zero_copy`; `STRIX_DS41_PF_XPORT_DIRECT=0` on either rank declines,
    and both ranks then decline together, inside the same collective registration): the grant is
    `max(s, released + slots)`, where `released` is the last receive slot whose consumers retired on the channel
    stream before this publication; the channel keeps one spare physical slot, so the GPU refills a send slot only
    after the next receive flag, which proves the peer received it, and the sender does not wait for its send
    completion (waiting cost ~18 us per decode exchange, measured).

  Measured 2026-12-13, 25G pair, same binary with the switch off/on: `strix-dist-gpu-probe` (host path,
  pair-maximum p50, 3 rounds): 64 B 21.1 -> 20.6 us, 20 KB 35.3 -> 34.6, 87 KiB 153.5 -> 95.8 (-38%), 160 KB
  167.9 -> 151.5 (-10%), 1 MB 560.1 -> 518.0 (-8%), p90 lower at every size. DS41 decode Channel (per-exchange
  trace, 118,179 exchanges): transfer after both ranks produced 34.3 -> 29.9 us mean, 34.0 -> 27.5 median; decode
  tok/s unchanged within noise (-0.08%), replies identical; ~94% of messages zero-copy.
- **GPU-direct** (`rdma_gpu_direct`, a `DeviceExchange`; `STRIX_RDMA_GPU_DIRECT`): device buffer to device buffer
  for the size router, beside the host transport. Each rank has a TX and an RX arena of `STRIX_RDMA_GPU_DEPTH` slots
  of `STRIX_RDMA_GPU_SLOT_MIB` MiB in device memory, registered with the NIC through dma-buf at the GPU address (the
  address the work requests use and the peer is told), and its own RC queue pair, connected over the host
  transport.
  - `start`: a message of at least `STRIX_RDMA_GPU_TX_DIRECT_MIN_BYTES` is sent straight from the caller's buffer
    (its allocation registered once through dma-buf, keyed by the HIP buffer id); a smaller one is copied on the
    device into the TX slot, once the slot's previous send has completed. Either way an event marks the data ready.
    At most 64 caller allocations stay registered: the least recently used one whose sends have completed is
    deregistered to make room, and while every one of them has a send in flight a new allocation takes the slot copy.
  - The progress thread waits for that event and for the peer's grant (its RX slot is free), writes a 64-byte
    identity header inline into the peer's header ring, then the payload. A message of at least 32 KiB moves as
    even parts (`STRIX_RDMA_GPU_PART_KIB`), each a write whose immediate carries the sequence, the part index and a
    last-part bit; a smaller one is one write.
  - The receiver checks each write is the part it expects next, and publishes a running part count; `finish`
    copies each part out of the RX slot as soon as it is published, overlapping the copy-out with the rest of the
    transfer. A message's last part is published only after its header has been checked against this rank's own
    exchange (sequence, size, plan, request, tag, layer), so later work on the stream runs after the check. The
    copy-out frees the slot and grants the peer its next use; with the caller's buffer as source, `finish` also
    waits for the send to complete before later work may reuse the buffer.
  - Integrity is RoCE's per-packet ICRC and RC delivery plus the header check. Failure: an error or a deadline
    poisons the exchange (the stream waits end, the host transport is aborted, `failure()` names the cause); a peer
    that dies is seen through the host transport's control descriptor. Setup is collective and checks that both
    ranks use the same depth, slot size and part size: if either rank cannot set it up (no dma-buf export or
    registration), both decline, and with `STRIX_RDMA_GPU_DIRECT` unset the pair keeps the host path with a
    receipt line. `STRIX_RDMA_INJECT=gpu-decline` makes one rank's setup fail (test fault).
  - Cancellation has two phases, as for the USB4 exchange: `signal_cancel` poisons the exchange from any thread and
    frees nothing; `retire_cancelled` joins the progress thread. The arenas, registrations and queue pair stay until
    the exchange is destroyed. `Communicator::cancel_retired()` is true only when the device exchange retired.

  Measured 2026-12-13, 25G pair (`strix-dist-gpu-probe`, `STRIX_PROBE_PATH=rdma-gpu`, pair-maximum p50, 3 rounds,
  every exchange verified word by word): 64 B 20.7 us, 20 KB 33.5, 87 KiB 61.2, 160 KB 93.0, 1 MB 389.6, 21 MB
  7,336 (2.9 GB/s, the link's practical ceiling); the host path with zero-copy at the same sizes: 20.5, 35.5, 95.8,
  151.5, 520.1, 11,044. After 2 ms idle: 76.7 / 126.5 / 181.2 us at 64 B / 20 KB / 160 KB. DS41 decode (the size
  router sends the communicator's 64 KB-1 MB messages over GPU-direct; decode exchanges stay on the Channel):
  +0.7-1.0% against `STRIX_RDMA_GPU_DIRECT=0`, replies identical; routing the decode exchanges themselves through
  the communicator measured slower (-0.6 to -1.1%), so the Channel keeps them.
- **Control channel**: the TCP connection opened first carries the queue pair exchange and the ready barrier,
  then stays open so a dead peer is noticed without waiting for an RDMA timeout.
- **Device and GID**: chosen by address. The rank takes the local address of its control connection and looks
  for the RDMA device whose RoCE v2 GID table holds that address (as an IPv4-mapped GID), so no device name or
  GID index is fixed in code or launch files; GID indices change when addresses are added or removed. The
  settings below override the choice.
- **Waits**: a wait for a completion spins on the completion queue for `STRIX_RDMA_SPIN_US`, then blocks on the
  completion channel until the NIC raises an event, so an idle rank uses no CPU. A wait for a message larger than
  `STRIX_RDMA_SPIN_MAX_KIB` blocks at once, without the spin.
- **Requirements**: Linux, an RDMA-capable NIC configured for RoCE v2, rdma-core (the `infiniband/verbs.h`
  headers and `libibverbs` at build time, the user-space provider for the NIC at run time), and a locked-memory
  limit large enough for the two registered slots (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` for a
  systemd unit or container). A registration failure names memlock as the likely cause.
- **Build**: CMake option `STRIX_USE_RDMA_TRANSPORT` (default `ON`). When the headers or the library are not
  found, or the option is `OFF`, the transport compiles to a stub: the spellings still parse, opening one throws
  `std::invalid_argument` naming what is missing, and TCP and USB4 are unaffected.

| Setting | Default | Meaning |
|---|---|---|
| `STRIX_RDMA_SLOT_MIB` | 256 | Size of each registered message slot in MiB (1..2048: one message is one work request, at most 2 GiB). A larger message is split into consecutive slot-sized big-path writes, each acknowledged by the peer before the next is posted; this fallback copies every chunk through the registered slots and does not overlap chunks, so it is a correctness path, not a fast one. Both slots are pinned for the life of the transport. |
| `STRIX_RDMA_WINDOW_MIB` | 4 | One message-window slot in MiB (0..256; 0 disables the window: every message then takes the registered-slot path exactly as version 1). Must be at most `STRIX_RDMA_SLOT_MIB` and match on both ranks; the handshake checks it. |
| `STRIX_RDMA_WINDOW_SLOTS` | 4 | Message-window slots per direction (2..16; no power-of-two requirement — the receiver keeps its own 64-bit sequence and checks the immediate against it). Must match on both ranks; the handshake checks it. |
| `STRIX_RDMA_SPIN_MAX_KIB` | 1024 | Largest message, in KiB, whose completion wait spins for `STRIX_RDMA_SPIN_US`; a wait for a larger message blocks on completion events at once (0..2097152; 0 spins at every size, the earlier behaviour). Not yet measured on a device: window messages between this cap and `STRIX_RDMA_WINDOW_MIB` lose the spin. |
| `STRIX_RDMA_SPIN_US` | 10 | Microseconds a wait polls the completion queue before blocking on completion events (0..1000000; 0 blocks at once). A longer spin keeps one core per rank busy during every wait that outlasts it. Measured 2026-12-13 (DS41 decode A/B, 25G pair): 300-1000 saves ~4-5 us per 20 KB+ exchange at the transport (probe p50, -15% at 20 KB) but converts to only ~+0.5-0.8% engine decode, at ~+9% engine CPU over the study; output token-identical in every arm. |
| `STRIX_RDMA_DIRECT` | 1 | Zero-copy registered regions (see above). 0: no region is registered and every message takes the window or big path, exactly as before. Must match on both ranks (registration is collective); the handshake checks it. |
| `STRIX_RDMA_DIRECT_MIN_BYTES` | 32768 | Smaller messages keep the ordinary path on both ranks (little copy to save; the grant costs a work request). |
| `STRIX_RDMA_DIRECT_WAIT_US` | 5 | How long a sender waits for a missing grant before taking the ordinary path (0..1000; 0: never waits, which also turns `STRIX_RDMA_DIRECT_LARGE_WAIT_MS` off). |
| `STRIX_RDMA_DIRECT_LARGE_WAIT_MS` | 50 | After `STRIX_RDMA_DIRECT_WAIT_US`, a same-size exchange larger than one window slot whose grant this rank has already sent waits up to this many milliseconds (capped by the transport timeout) for the peer's grant, in 50 us sleeps between non-blocking receive polls; it leaves early when the peer's ordinary-path message for this exchange arrives (0..10000; 0: no wait, the earlier behaviour). Not yet measured on a device. |
| `STRIX_RDMA_GPU_DIRECT` | unset | GPU-direct beside the host transport (see above). Unset: attempted, both ranks decline together if either cannot (host path only, with a receipt line); `0`: off; any other value (`1`): required (a decline fails the open). |
| `STRIX_RDMA_GPU_DEPTH` | 4 | GPU-direct slots per direction (2..32). Must match on both ranks; the setup checks it. |
| `STRIX_RDMA_GPU_SLOT_MIB` | 8 | One GPU-direct slot in MiB (1..1024), the device exchange's capacity; the communicator chunks larger messages. Must match on both ranks; the setup checks it. |
| `STRIX_RDMA_GPU_PART_KIB` | 96 | GPU-direct pipelining: a message of at least 32 KiB is written as max(2, ceil(size / this)) even parts (4 KiB multiples, at most 127), each with its own completion; the receiver publishes a running part count, holding a message's last part back until its header check, and `finish` copies each part out as soon as it is published, overlapping the copy-out with the rest of the transfer. 0: one write per message. Measured (probe, 3 rounds, against one write per message): 87 KiB 66.9 -> 61.2 us, 160 KB 105.8 -> 93.0, 256 KB -> 132.6, 1 MB 402 -> 390, 21 MB 7,452 -> 7,336; below 32 KiB unchanged. Must match on both ranks; the setup checks it. |
| `STRIX_RDMA_GPU_TX_DIRECT` | 1 | GPU-direct sends a message of at least `STRIX_RDMA_GPU_TX_DIRECT_MIN_BYTES` straight from the caller's buffer (its allocation registered once through dma-buf, keyed by the HIP buffer id), without the TX-slot copy; `finish` then also waits for the send to complete before later work may reuse the buffer. 0: always the TX slot. |
| `STRIX_RDMA_GPU_TX_DIRECT_MIN_BYTES` | 131072 | Smaller messages keep the TX-slot copy (cheaper than the lookup and the send-completion wait). |
| `STRIX_RDMA_INLINE_BYTES` | 256 | Largest payload posted inline in the work request, which saves the NIC a DMA read (0..1024; 0 never inlines; the driver may grant less). |
| `STRIX_RDMA_QP_TIMEOUT` | 14 | Queue pair ACK timeout exponent: 4.096 us x 2^n per attempt (0..31). |
| `STRIX_RDMA_DEV` | unset | Use this RDMA device instead of the one found by address. |
| `STRIX_RDMA_SGID_IP` | unset | Match the GID against this IPv4 address instead of the control connection's local address. |
| `STRIX_RDMA_GID_INDEX` | unset | Use this GID index (0..255) instead of the one that matches the address. |
| `STRIX_RDMA_INJECT` | unset | Test-only fault injection: a comma-separated list of named faults. `skip-sequence=N`: this rank never posts message N (the counter still advances), so the peer's always-on sequence check — or, for a big-path message, this rank's own waits — fails by name. `gpu-decline`: this rank's GPU-direct setup fails, so both ranks decline it together. Off by default; an invalid spec fails at open. |

#### Keeping the RDMA backend building

The RoCE v2 backend (`src/dist_rdma.cpp`) implements `Transport` (the host path, including the opt-in zero-copy
calls) and `DeviceExchange` (`rdma_gpu_direct`). It compiles for real where rdma-core is present (the
`infiniband/verbs.h` headers and `libibverbs`; `STRIX_USE_RDMA_TRANSPORT` defaults to `ON`), which the HIP build job
in CI installs; elsewhere it compiles to a stub. No test needs RDMA hardware:
- `src/dist_rdma_protocol.hpp` holds the wire rules both ranks must compute identically, or check a peer against:
  the immediates, the handshake and GPU-direct setup checks, GID selection, the part split and the part
  publication order, the queue sizes, the identity header. `src/xport/zero_copy_grant.hpp` holds the decode
  Channel's zero-copy grant. Neither includes rdma-core or HIP, and `strix-dist-rdma-protocol-tests` (a host test,
  run by the host CI job) checks them, along with the zero-copy calls on `Transport`. A change to these rules is a
  protocol change: both ranks must run the same build.
- The backend overrides the virtual calls of `Transport` and `DeviceExchange`; wrappers such as
  `xport::BorrowedTransport` forward the zero-copy calls (the same test checks the forwarding).
- The decode Channel's slot and release rules (`slot_count()`, `note_released()`, the depth check in `tx()` /
  `send()`): the zero-copy grant and the spare slot in `src/xport/channel_impl.hip` are argued from them.

With an RDMA pair at hand, `strix-dist-tcp-probe rdma-listen PORT` / `rdma-connect HOST PORT` starts with a one-way
check of the transport contract (200 messages one way, then exchanges, so the ranks' send counts differ), and one
`strix-dist-gpu-probe` run covers both paths, every exchange verified word by word: on rank 0
`STRIX_PROBE_PATH=rdma STRIX_PROBE_RENDEZVOUS=<rank 0 address>:<port> strix-dist-gpu-probe 0`, then the same with
`1` on rank 1. Rank 0 prints an `rdma-host` and a `gpu-direct` line per size and each rank's transport state with
its zero-copy counts.

## Automatic USB4 pairing

Cabling is not assumed: any number of cables, straight or crossed, 20 or 40 Gb/s links, and stream device
numbers that change between boots. `usb4_host_auto` builds the pairing at startup:

1. **Candidates.** The stream entries of the layout file (`$STRIX_DIST_USB4_LAYOUT`, default
   `/run/usb4stream-layout.json`): keys `<service>/<stream>` with a `device`. A stream is opened only if the
   service is present under `/sys/bus/thunderbolt/devices` (a peer is attached on that port on this boot; a stream configured on a domain
   whose controller is down is never opened). Link rate and lanes (both directions) and the peer's identity
   come from the XDomain's sysfs entries. sysfs decides: the layout is written at one moment and can be stale both
   ways (streams of a link that went down still listed as openable, or live streams listed as unattached by a
   layout written during boot). `Usb4AutoOptions::exclude` / `$STRIX_DIST_USB4_EXCLUDE` (device files or keys)
   keeps streams out explicitly. Streams are opened non-blocking, so a stream whose link is down fails at once
   instead of waiting for it (the explicit-list `usb4_host` opens the same way, then switches to blocking I/O).
   The plan reads after the handshake wait at most 20 s (poll), so a peer or link lost during pairing fails it
   instead of blocking it.
2. **Handshake on every opened stream.** Messages are 64-byte units: hello (protocol version, rank, process
   nonce, the sender's stream index, device number and open generation, host name, CRC-32C) and acknowledgement
   (the same, plus the peer's nonce, stream index and generation, which proves both directions). With the stream
   module in use, frames written before the peer has opened its end can hold back later frames of that
   direction, so rank 0 never writes first:
   - rank 1 sends a hello every 250 ms; without an answer within 1.5 s of opening it closes the stream, waits
     0.5 s and opens it again (fresh rings, next generation);
   - rank 0 answers each new hello (nonce and generation) with its hello and an acknowledgement in one write,
     and reopens at once when it reads the peer's CLOSE (its own CLOSE then finds rank 1's end closed);
   - rank 1 acknowledges rank 0's hello.
   Every unit written is consumed by the other side inside the handshake, so the streams are clean afterwards.
   Units that are not valid handshake units (left over from an earlier session) are skipped and counted. After
   the first stream pairs, the others have a grace period (5 s by default).
3. **Rejection with reasons.** Streams that do not complete are closed and listed in the receipt (no answer,
   one direction only, reopen count, last error). Streams answered by a different peer process, or by a process
   with the same rank, fail the pairing: two jobs or two rank-0 processes are on the link.
4. **Order and plan.** Accepted streams are ordered by rank 0's stream index. Rank 0 completes a stream only on
   rank 1's acknowledgement, so its set is a subset of rank 1's; rank 0 sends its set (in that order) on its first
   stream, rank 1 finds it, keeps exactly that set in the plan's order (closing any extra stream) and echoes it.
   The striping order alternates cables starting with the plan's first cable. With
   `STRIX_DIST_USB4_FAST_CABLE_FIRST` on rank 0 (default 1; `=0` keeps the index order) the streams of the cable with the higher
   sysfs link rate come first (equal rates keep the index order), so a one-stream message takes the faster cable.
5. **Per-cable capacity.** The streams of one cable (one XDomain) are measured together with a short exchange
   in both directions (16 MiB by default, a 64-byte barrier on the cable before each of five repetitions, the
   median after a warm-up, contents checked). The measured
   rate in Mb/s, shared equally among the cable's streams, becomes the integer striping weight. With
   `STRIX_DIST_USB4_CALIBRATE=joint`, a caller that declares the joint-calibration capability, the probe on and
   more than one stream, the weights are measured again with every cable at once (opt in; unset keeps the
   per-cable weights). `STRIX_DIST_USB4_CABLE_CEILING=N` (opt in, per mille of the cable's sysfs link rate, 1..1000;
   unset or 0 = no ceiling) then limits the total of one cable's streams to that share of its link rate; a cable
   without a known rate keeps its measurement. No ceiling value is compiled in. Rank 0's measurement decides and
   travels in a second plan. With `probe_bytes = 0` the weights come from the link rate.
6. **Receipt.** `Usb4Topology::receipt()` lists, per stream, the local key and device, domain, port, cable label,
   link rate, the peer's device and index, the cable's measured rate and the weight, and every candidate not
   used with its reason. The two-node fixtures print it at startup.

Fewer live cables or streams simply give a smaller plan. TCP is never chosen automatically; it stays an explicit
debugging transport.

What the stream service could expose to make this simpler (none of it is required):
- the peer's stream identity per stream (host UUID, service and stream name, device number) once the rings are
  up, which would make the hello round confirmatory only;
- a per-stream state (rings started, peer open, peer closed) readable without opening the device;
- the XDomain link state and lanes in the layout file, refreshed on hot-plug, with a generation counter;
- an rx polling mode (`rx_napi`/`spin_us`) as a per-open option, so a job can choose it without module
  parameters.

## Host transport integrity, single CRC and pipelined chunks

With per-stream integrity on (`STRIX_DIST_USB4_INTEGRITY`, default 1) every piece of every stream carries a
sequence number and the CRC-32C of its payload (the vector provider from 1 KiB where the CPU has it), checked by
the receiving link in the posted buffer before the piece counts as delivered. Each link also folds those piece CRCs
into the CRC-32C of the whole message it moved (one carry-less multiply per piece, no second pass), and the
transport folds the streams' digests in message order (`link::VerifiedExchange`, `link::ExchangeDigests`).

The host defaults keep single CRC, pipelined chunks of 4 MiB, eager link ownership and
fastest-cable-first ordering. GPU-direct uses wave-release scatter. The mixed layout
weights each ring by link rate by default. All-Direct starts with equal parts.
Every cached TX also requires a system-release event. The transport scheduling changes below
need separate two-rank device qualification before making a latency or model-identity claim.

| switch | default | what it does, and the off switch |
|---|---|---|
| `STRIX_DIST_USB4_SMALL_RESEND` | 0 | Small (eager) messages go without a copy; damage to one fails the transport by name instead of being resent. A message the caller marks resendable (the seal below) and any message begun behind a still-unacknowledged retained message keep a copy regardless, so a resend round never reaches a message that is gone. `1`: every small message is kept until acknowledged and repaired. |
| `STRIX_DIST_USB4_EAGER_OWN` | 1 | The eager loop owns each link for the exchange (`Link::Exclusive`, try-lock only) and gives it back before it sleeps in `poll()`. `0`: every step takes the link locks. |
| `STRIX_DIST_SINGLE_CRC` | 1 | Only over a transport that verifies delivery: chunk trailers carry a flag instead of a payload CRC and the staging buffers are not read a second time. The collective ends with a seal unit each way whose CRC is the CRC-32C of everything the rank sent (every chunk with its trailer, in order); the peer compares it with the digest of what its links accepted. `0`: the two-pass payload CRC. |
| `STRIX_DIST_HOST_PIPELINED` | 1 | Same condition: a chunk's exchange returns once its bytes are handed to the driver and the peer's chunk has arrived, without waiting for the acknowledgement; the staging slab stays resendable in place (never copied) and the collective settles once after its seal. The seal is sent resendable, so a frame lost in the last chunk is repaired with the seal behind it. `0`: every chunk is an acknowledged exchange. |
| `STRIX_DIST_HOST_RX_TRYLOCK` | 0 | Allow a host receiver that moved bytes to defer a contended send pass. Urgent ACK, NACK and resend requests and idle passes retain blocking send progress. |
| `STRIX_DIST_HOST_CHUNK_BYTES` | 4194304 where the route enables chunking | Any other size (`1048576` = the earlier default; an engine resolver that states its own value keeps it); `0` = one piece. |
| `STRIX_DIST_USB4_FAST_CABLE_FIRST` | 1 | See "Order and plan". `0`: rank 0's stream index order. |
| `STRIX_DIST_USB4_CALIBRATE` | per-cable weights | `joint`: see "Per-cable capacity". |
| `STRIX_DIST_USB4_CABLE_CEILING` | 0 (none) | `N` per mille of the cable's link rate. |
| `STRIX_DIST_ROUTE` | `table` | `auto_loaded`: the `auto` size-grid measurement taken while a memory-read load runs on each rank's device. The load and the idle gap are declared, never compiled in: `STRIX_DIST_ROUTE_LOAD=ring=BYTES,passes=N,blocks=N,gap_us=N,gap_up_to=BYTES`, required with `auto_loaded`. A calibrated host band ends at the host capacity: when the host path wins the largest grid size the table ends in `<capacity>:host,inf:gpu`, as `STRIX_DIST_ROUTE=host` does. |
| `STRIX_DIST_GPU_WEIGHTED` | 1 mixed, 0 all-Direct | `1` weights each ring by its link rate. Explicit `0` forces equal parts and disables cable shares. |
| `STRIX_DIST_GPU_SPREAD_CABLES` | 0 | `1` spreads the ring order across controllers and cables before applying the stream limit. |
| `STRIX_DIST_GPU_CABLE_SHARES` | 0 | `1` divides each cable's weight among its active rings. Enables weighting unless explicitly disabled. |
| `STRIX_DIST_GPU_SCATTER_FENCE` | `release` | Wave-level release fences in the scatter kernel. `seq_cst`: the block-level fence. |
| `STRIX_DIST_GPU_FUSED_PAIR` | 1 | Direct replay (graph) only. Records a pair with no work between its scatter and gather, disjoint source and destination, and a grid of at most the device's co-resident workgroup capacity as one launch instead of two (`gpu_direct_pair_plan.hpp`). Same words, checksums, headers and failure codes: an EXACT schedule change. Local to the rank; the wire is unchanged. `0`: two launches. |
| `STRIX_DIST_GPU_BATCH_STEP` | 1 | Coalesces sequential per-link `RETIRE`, `PREPARE_SLOT`, and `SUBMIT` operations into one `SGU_IOC_STEP` syscall when the kernel driver advertises `SGU_CAP_BATCH_STEP`; transparently falls back to individual ioctls otherwise. Local to the rank; wire bytes, sequences and headers are unchanged. `0`: force individual ioctls. |
| `STRIX_DIST_COLLECTIVE_TOPOLOGY` | `auto` | Collective routing for `world >= 3` (`BasicPeerSet` / `all_gather_auto`): `auto` uses full mesh when all direct links exist or bidirectional 1D ring when only ring-neighbor links `(rank +/- 1) mod world` exist; `ring` forces 1D ring routing; `mesh` forces full-mesh routing (rollback). Exact bitwise gather and rank-ordered reduction. |
| `STRIX_DIST_GPU_EVENT_WITNESS` | 1 | Required for cached TX under both scatter forms. Explicit `0` is refused. |
| `STRIX_DIST_LOCKSTEP_CHANNEL_BYTES` | 0 | Lockstep only. Positive values route payloads up to and including the byte limit through Channel. Both peers must have host streams and Direct rings. |
| `STRIX_DIST_GPU_GAP_PREPOST` | 0 | With preposting enabled, `1` prepares the next RX while the current producer runs. Both ranks agree before use. |
| `STRIX_DIST_GPU_SPIN_US` | 300 | Idle spin budget in microseconds for the Direct progress worker. |
| `STRIX_DIST_GPU_RX_LEAD_US` | 0 | Diagnostic delay between posting RX and waiting for the producer. |
| `STRIX_DIST_GPU_TIMING` | 0 | Record scatter, exposed wait, and gather times using system-release events. |
| `STRIX_DIST_GPU_AWAKE_CPUS` | unset | Optional comma-separated CPUs to keep awake during active exchanges. |
| `STRIX_DIST_USB4_READ_CPUS`, `STRIX_DIST_USB4_WRITE_CPUS` | unset | Optional CPU lists with one entry per host stream. Invalid lists and failed affinity requests stop setup. |
| `STRIX_XPORT_SMALL_SPIN` | unset | `auto` enables small-message spinning for a nonzero eager size. Explicit `0` and `1` select the policy directly. |

Both ranks must run the same values. With pairing, the single-CRC choice travels in the pairing plan (protocol 3)
and a difference fails both ranks by name before any exchange; without pairing the first chunk's trailer names it.
A route table measured with a different mode or load declaration than the peer's is refused
("the ranks calibrated differently").

Repair with a lazy acknowledgement: a pipelined chunk and every kept copy are resent from the first piece the peer
reports missing or damaged, or by the acknowledgement clock when the report itself is lost. A blocking send
(`STRIX_DIST_USB4_EAGER=0`) behind an unacknowledged pipelined chunk waits the linger (`STRIX_DIST_USB4_LINGER_US`)
and then keeps a copy of its own message only; the chunk stays in its slab until the settle.

Both ranks agree on the ring order and split policy during setup. In mixed mode the
host topology supplies the XDomain rates. For weighted all-Direct, each rank reads
the slower of the two sysfs link rates (speed times lanes) and compares the vector
in physical ring order after HELLO. A disagreement discards the entire rate vector.
An unknown active rate gives equal parts per ring under the per-ring rule.

With `STRIX_DIST_GPU_CABLE_SHARES=1`, each active cable shares its rate equally among its
active rings. A two-ring message on separate cables gets each cable's full rate even if a
third idle ring shares one cable. An unknown active rate gives each cable an equal share.
A weighted cut whose largest part would overflow a slot, or whose smallest part would fall below
the smaller of the minimum part and the equal part, keeps the equal parts. The host test
`strix-dist-gpu-direct-parts-tests` checks the cuts for unequal rates, one cable and odd byte counts.

The default scatter issues a release fence in every wave before the block barrier.
`STRIX_DIST_GPU_SCATTER_FENCE=seq_cst` selects the block-level form. In both forms the
host-mapped producer word tells the worker when to start querying the event. The worker must
observe the event created with `hipEventReleaseToSystem` before TX SUBMIT, including one-way
transfers, prepost hits, the last exchange and tracing. Reuse of an RX slot requires the
consumer's system-release event. A DMA completion releases only the local TX slot.

## GPU-direct exchanges (`gpu_direct.hpp`)

With streams in the driver's gpu_direct mode, an exchange goes from a device buffer to the peer's device buffer
without host copies: `Communicator(group, control, usb4_gpu_direct(...), max_bytes)`, with the same `exchange` /
`start` / `finish` calls. `control` is a host-path transport (the pairing, the setup messages, and messages larger
than the GPU-direct capacity).

- **Streams.** The layout's streams whose configfs `gpu_direct` reads 1; this code never writes that attribute.
  Host-path pairing skips them. A gpu_direct stream pairs with the stream of the same name at the other end of
  the same cable; the cable map comes from the host-path streams of that cable, so every cable keeps one
  host-mode stream. The endpoint identity reported by the driver (QUERY) must name the peer host of that cable.
  Pairing keeps rank 0's XDomain and stream name order. With `STRIX_DIST_GPU_SPREAD_CABLES=1`
  it spreads that order across controllers and cables before applying the stream limit.
  Both ranks must use compatible setup code. They agree on the
  epoch, pool identity, route, geometry and prepost policy and verify the HELLO on each ring.
  The SGU ioctl layout and the 64-byte data header are unchanged.
- **Startup diagnostics.** After opening each ring, setup samples ConfigFS
  `config.gpu_poll` and `module.gpu_poll`. The receipt infers `completion_inferred`
  from those values, using the module parameter when ConfigFS reads `-1`.
  The UAPI does not report the active session mode. Configuration can change
  between open and this observation. The snapshot also records `gpu_stall_ms`,
  `gpu_poll_budget`, `thunderbolt.clx`, `throttling` and `latency_qos_us`.
  Unreadable values are marked unknown. For a controlled
  latency trial the host owner can provision `gpu_poll=1` before open, `gpu_poll_budget=256`
  and `gpu_stall_ms=0` on both hosts. The last setting disables driver stall detection,
  so keep finite application and process deadlines. Record CLx and power policy. Setup
  reads these settings and never changes the driver, firmware or IOMMU.
- **Arenas.** Per stream, a TX and an RX window of `ring_frames` x 4 KB in device memory, exported as DMA-BUF and
  imported once; `depth` slots (4) per direction, `floor((ring_frames - depth) / depth)` frames each (1 MB with
  1024 frames). The terminal frame of every operation is built and checked by the kernel (patch 0016): epoch,
  sequence, payload size, frame count, slot.
- **One exchange** (sequence k + 1, slot k % depth, on `floor((bytes + 64) / min_part)` streams, at least one):
  1. `start`: a scatter kernel copies the caller's buffer into the TX slots and writes a 64-byte header after
     the last part: magic, sequence, plan, request, size, collective tag, layer and a checksum of every 4-byte
     word, sum of `(w ^ (i * 0x9E3779B1)) * (2i + 1)`. Then an event is recorded. The RX slot's previous
     operation is retired once the CPU has seen its consumer copy complete.
  2. The worker submits any missing RX, witnesses the producer event and submits TX.
     It requests one EVENT per pending receive ring per sweep. Once all parts land, it publishes
     k + 1 before retiring observed TX completions. A send-only transfer skips publication.
     Lazy TX completions are collected at reuse or quiescence.
  3. The stream waits for the flag (`hipStreamWaitValue64`). A gather kernel checks the flag's failure
     value, copies the RX slots into the caller's buffer and checks the received header against this rank's
     identity and the checksum of the received words. Then the consumer event is recorded. Neither call waits on
     the CPU for the GPU.
- **Order and identity.** Both ranks post and submit in sequence order. A TX that reaches the peer before its RX
  is posted waits on end-to-end flow control. If the ranks disagree on the order or the size, the kernel's
  terminal check fails (`GpuQueueTerminalMismatch`). If they disagree on the plan, the request, the collective
  or the layer, the receiving GPU refuses the exchange. A checksum mismatch is refused too. No mismatch can
  deliver shifted or foreign data.
- **Failures.** Every exchange has a deadline (30 s). On a host-side error (deadline, refused terminal, driver
  error), the progress thread stops every queue of the pair. The peer's operations on those streams then
  fail, or reach their deadline, so both ranks stop. It then writes the failure value into the flag. A gather that sees the
  failure value, or refuses a header, records the reason in host-mapped memory and traps. The stream's queue
  faults, so nothing enqueued after it consumes the buffer, and later HIP calls on the stream fail.
  `failure()` (and every later `start` / `finish`, which throw it) gives the GPU's reason, the peer's tag and
  layer, and the host-side cause. The destructor always drains the progress thread.
- **Opening.** The stream device is opened non-blocking. EAGAIN / EINTR are retried for at most the setup
  timeout, and the configfs state is checked between attempts.
- **Any size.** Bytes that are not a whole 4-byte word travel zero-padded in the last word; only the real bytes
  are written. Parts are `ceil(wire / used)` rounded up to 64 B and checked against the slot before any launch.
  Messages above the capacity are exchanged in capacity-sized chunks.
- **Completions.** The scatter's last block stores the sequence into host-mapped memory after a system-scope fence.
  The progress thread polls that word (no HIP call while the caller launches work), then confirms with the
  producer event once before SUBMIT. A job ends when every RX has landed; TX completions are consumed later
  (`STRIX_DIST_GPU_LAZY_TX=0` waits for them), at the latest before that TX slot is reused or at drain. The
  gather loads the completion flag once per block.
- **Epochs.** The wall clock in ns, above both ranks' clocks, never random: the driver refuses an epoch lower than
  a device's last one.
- **Size router.** `STRIX_DIST_ROUTE` unset (or `table`) is the measured default:
  - with host streams (a mixed layout such as data0 host + data1 gpu_direct): up to 64 KB on the host path, two
    rings up to 1 MB, above that the host path up to the host capacity (the entry follows `resize_bytes`), and
    only beyond it the mixed route with 35 % of the bytes on the host path
    (`65536:host,1048576:gpu:2,MAX:host,inf:mix:RINGS:35`). Large messages are prefill exchanges that overlap
    compute: idle the mixed route is the fastest (64 MB 3.39 GB/s against 2.67 on the host path), but under GPU load
    the rings' DMA falls to about 1 GB/s while the host path keeps 1.92 GB/s (the mixed route 1.42);
  - without host streams (every stream gpu_direct): one ring up to 32 KB, two rings up to 256 KB, every ring above.

  Other values:
  - `auto` measures the host path and the device exchange on 1..rings rings at a grid of sizes when the Communicator
    is built, at idle, and rank 0's table is applied by both ranks. On the hardware it chose worse than the table.
  - `gpu`, `host`, or an explicit table `UP_TO:host|gpu[:RINGS],...`.

  The host path is never chosen when the transport is only a TCP control channel. A requested ring count is raised
  to the fewest rings whose slots hold the message.
- **Mixed route.** A table entry `UP_TO:mix:RINGS:HOST_PERCENT` sends the head of a message (HOST_PERCENT % of
  the bytes, a multiple of 64 B, at most the host bound) over the host path and the rest over RINGS rings, both
  at once. The host part carries its own trailer and CRC; each part lands at its own offset of the receive buffer,
  so the delivered bytes, and every reduction that reads them, are those of either path alone. This uses the
  host streams and the GPU-direct rings of a mixed layout together for large messages. `set_routes()` replaces the
  table between exchanges (both ranks, same table); the probe sweeps host shares with `STRIX_PROBE_MIX`.
- **Sliding window** (`STRIX_DIST_GPU_SLIDING_WINDOW=1`, default 0 on both ranks). Experimental
  EXACT schedule for symmetric multi-chunk GPU-direct payloads, including the ring portion of mixed
  routes. Fill up to queue depth, gather in sequence and refill a slot only after TX retirement
  and the gather event. One ordered stream per direction reuses the two checksum scratch areas.
  Chunk boundaries, layer offsets and headers stay unchanged. Set the same policy on both ranks.
  `STRIX_DIST_GPU_CHUNK_OVERLAP=0` delays the fill until finish. One-way, trace and GPU timing
  runs retain the serial schedule. Device identity and performance qualification are pending.
- **Receive posted ahead.** Outside a sliding window, each symmetric exchange on the rings posts the next exchange's receive before its own TX
  (`STRIX_DIST_GPU_PREPOST`, default on; 0 off). The peer can only send exchange k+1 after receiving exchange k, so it
  always finds its receive descriptors posted.
  - Why: on these controllers a TX that starts while the peer's GPU receive ring is empty can wait about 100-200 ms
    for E2E credits. Back to back, that happened in 9-15 of 3000 exchanges at every size from 20 KB to 1 MB and on a
    single ring; with the receive posted ahead, in none of 18 000 (p50 +2 µs). Host-mode rings keep their receive ring
    full and never showed it. The credit mechanism is inferred from these measurements, not proven.
  - The next exchange's geometry comes from `DeviceExchange::expect_next()`: the communicator gives the next chunk of a
    chunked message exactly, and otherwise a message of the same size again.
  - A wrong guess is seen the same way by both ranks, which make the same calls; both then complete one internal
    exchange of the guessed geometry (scratch buffers, a control identity) that posts the real one's receive.
  - `Communicator::quiesce()` consumes a receive posted ahead and drains outstanding TX. Call it on both ranks at the same point
    before staying idle for long (e.g. at the end of a request in a server): a posted receive counts against the
    driver's DMA deadline (30 s).
- **Lockstep on a single HIP stream.** `LockstepLink` leaves `usb4auto` on Channel
  and uses Direct for all `usb4gpu` data by default when rings are available. With a
  positive threshold on `usb4gpu`, Channel owns the host streams throughout the pass.
  The communicator uses an all-GPU ring table, even when a large message needs several
  chunks. Before starting Channel, both ranks verify their peer rank, capacities,
  inclusive payload threshold, ring table, effective CRC mode and Channel configuration.
  Only the payload counts towards this threshold. Eager host progress separately
  considers the frame including its trailer.
  Use `Schedule::next_direct` to hint only the immediately following Direct
  payload in the same pass. Pass zero before Channel work and at the end of
  every pass, including repeated passes. A posted RX counts against
  `gpu_stall_ms` throughout any gap. The next Direct call posts a fresh RX.
  Consecutive chunks within a Direct message still prepost. Slot reuse follows stream order,
  and the next Channel message carries its deferred CRC. Switching routes needs
  no host drain or dummy exchange. Call `quiesce` at the final boundary on both ranks
  to seal any remaining CRC and retire Direct work. This opt-in EXACT schedule
  leaves model defaults unchanged.
  The no-model `strix-dist-spaced-bench --mode lockstep-ep2` checks each of 48
  data messages and a short tail per pass, then reports route counts, prepost
  misses and latency by payload size. Run both arms with identical host streams,
  ring layout and capacities. Compare with threshold zero on both peers.
- **Blocking wait.** After worker completion the next caller also waits for the previous gather
  for messages up to 64 KiB (`STRIX_DIST_GPU_BLOCK_WAIT=N`, 0 off, 1 every size). This keeps
  the caller out of the HIP runtime while the worker needs the producer event.
- **Fallback.** `usb4_gpu_direct_streams()` exchanges both ranks' attached gpu_direct stream counts before any
  setup. When either rank has none, the apps continue on the host path (`usb4gpu` keeps its host streams;
  `usb4gpu4` opens `usb4_host_auto`), and both ranks make the same choice. A failure later in the setup throws
  with its cause (fail closed).
- **Every stream in gpu_direct mode** (`usb4_gpu_direct_all`). A TCP connection over Ethernet carries only the
  rendezvous: inventory, epoch, pool identity, session parameters, barriers, the ring order. Then:
  - **HELLO.** An in-band HELLO on every ring gives the cable map, since a ring is point to point. Crossed cables and
    stream numbering that differs between the hosts are accepted; a ring whose HELLO endpoints do not match its
    QUERY identity both ways is refused.
  - **Ring order.** Rank 0 orders rings by median 64 B round-trip time. With
    `STRIX_DIST_GPU_SPREAD_CABLES=1` it spreads that order across controllers and
    cables. Ring 0 carries one-ring messages.
  - **Ring limit.** `max_streams` keeps the first rings of that agreed order.
  - App transports: `usb4gpu4:HOST:PORT` (rank, batch) and `usb4-gpu4:HOST:PORT` (prefill), where rank 0 listens on
    PORT.
- **Recovery.** Not automatic. A failed exchange poisons the session, and both ranks must restart it. The
  driver's RECOVER with a fresh epoch, coordinated over the control transport, is the intended path and is not
  implemented.
- **Test without hardware.** `strix-hip-dist-gpu-direct-tests` runs two ranks on one GPU against a fake of the
  queue ioctls. It checks exchanges of 12 B to the full capacity and chunked larger messages through the
  Communicator, byte-exact. Failure cases run in child processes: a size mismatch (terminal check), a collective
  mismatch (GPU refusal naming the peer's tag), and a silent peer (deadline). In each case both ranks stop with
  the cause.
  The fake pairs operations in physical (FIFO) order. Further cases: sizes at every slot edge and odd sizes with
  guard bytes; the bootstrap with crossed, renumbered and foreign rings followed by byte-exact exchanges; dropping
  rings after the bootstrap; the router's calibration on two threads.

## Expert parallelism of the deepseek41 MoE layer

Each rank runs the router and the shared expert on the same inputs (replicated, identical bits), computes the
routed experts it owns (ids below or above the split, `restrict_routes`), forms the sum of its half
(`enqueue_half_sum`), exchanges it, and forms `(shared + low) + high` (`enqueue_canonical_sum`). This is the
single-node combine operation by operation, so both ranks produce the single-node output bitwise. The raw slot
vectors can be exchanged instead (`TagKind::raw_slots`) when the experts are not split by id.

Overlap: a rank enqueues the router, its routed experts and its half sum, starts the exchange, enqueues the shared
expert (replicated, independent of the exchange) and then finishes the exchange and forms the canonical sum. The
shared expert's GPU time hides the transfer. The order of operations inside every sum is unchanged, so the bits are
the same with and without overlap.

## Measurements, GPU-direct on 2 rings (data1 of both cables) vs the host path on 2 streams (data0)

Probe `strix-dist-gpu-probe`: GPU producer, exchange, stream synchronize; every received word is checked, and all
exchanges were byte-exact. The probe synchronises the two ranks before every timed exchange (`STRIX_PROBE_SYNC=0`
restores the former free-running loop) and reports both ranks' percentiles and the pair maximum, so the 1 MiB figures
no longer flip between runs: host path, 1 MiB, pair maximum p50 300-318 µs (26.4-27.9 Gb/s per direction, three
fresh-process runs) with the rendezvous, against a bimodal 168-521 µs spread without it.

| p50 µs | 64 B | 20 KB | 160 KB | 21 MB |
|---|---|---|---|---|
| host path, 2 streams | 26 | 36 | 146 | 15 074 |
| GPU-direct, 2 rings | 33 | 53 | 95 | 7 491 |
| GPU-direct, 2 ms idle before each | 110 | 565 | 753 | 7 901 |
| host path, 2 ms idle before each | 599 | 350 | 263 | 15 590 |

- With the gather loading the completion flag in every thread, it ran at ~1.2-4 GB/s (131 µs at 160 KB). With one
  load per block it takes 10.9 µs.
- Reads of the RX arena itself run at full speed, before and after DMA (5-8 µs for copy or checksum kernels up to
  1 MB).

deepseek41 runner, 40 layers, two nodes. Tokens, batch requests and logits were identical to the host path in
every run.

| workload | host path | GPU-direct, every size | size router (auto) |
|---|---|---|---|
| decode, tok/s | 20.15 | 13.7-15.8 | 20.18 |
| batch N=8, ms/step | 126.0 | 122.7-123.5 | — |
| prefill 8K row split, tok/s | 566.5 | 568-583 | 556 |

With every size on GPU-direct, decode loses because small exchanges follow idle gaps and the GPU rings complete
through interrupts (no polling).

## Measurements, four streams on two cables (kernel with receive polling)

- Round trip of a 20 KB message: 32 us p50 / 58 us p99 striped over 4 streams, 57 / 68 us on one stream; 120 KB:
  77 / 82 us. Default: every stream for every message (`min_part_bytes` 0).
- 21 MB exchange: 4.7 ms; 42 MB: 9.3 ms (about 4.7 GB/s per direction). Each cable carries 17-19 Gb/s per
  direction whatever its link rate (20 or 40 Gb/s): the host path is the limit.
- A rank killed during 42 MB exchanges: the other rank fails about 2 s later with the cause ("the peer closed the
  stream"), and nothing hangs.
- Two-node decode of the deepseek41 runner (40 layers, tensor-parallel attention, 81 exchanges per token): with the
  shared expert overlapped with the half-sum exchange, 17.70 tok/s (56.5 ms/token), against 16.94 tok/s
  (59.0 ms/token) in the serial order. Same tokens on both ranks and in every variant.

## Measurements (node1 <-> node2, one USB4 cable, two streams, host path, interrupt-driven module)

- Expert parallelism by halves over USB4 between the two nodes: the output of layer 20 equals the single-node
  output bitwise on both ranks (1 and 6 rows, 20-30 inputs each), and the two ranks' outputs agree.
- Back-to-back exchange of one layer's half sums, staging included: 71-151 us (1 row, 20 KB) and 142-198 us
  (6 rows, 120 KB) per exchange; the link alone (`strix-dist-tcp-probe usb4`): 42-51 us and 133-143 us round trip.
- After the receiver has been idle for 1-3 ms (the compute between two layers' exchanges), the first message is
  late: round trip p50 75-360 us at 20 KB and p99 1-3 ms, with blocking or polled reads alike. Clock-aligned
  timelines of the layer runs show single receives delayed by 1-2 ms. This is in the receive interrupt path of the
  loaded stream module (no receive polling); the per-layer exchange needs a polled receive path before expert
  parallelism pays.
- `strix-dist-tcp-probe` over the 1 GbE LAN between the two nodes: round trip 56 us at 64 B, 410 us at 20 KB,
  0.118 GB/s one way. TCP over this link is for bring-up only.

## MiniMax grouped async start

MiniMax grouped prefill enables `start_async` on its own communicator by default,
without setting the global async environment switch. Each grouped call requires
every member to have at least `STRIX_MM_PF_ASYNC_MIN_ROWS` rows (default 2048;
0 = unconditional); rejected groups use ordinary start/finish with the same
scheduling as `STRIX_MM_PF_ASYNC_START=0`. Admitted calls publish each member's
receive destination at start and guards it with a startup-allocated last-reader
event. The worker protects pinned receive staging before reuse. A source-free
event guards the next producer; `STRIX_MM_PF_LATE_SRC_FENCE=0` instead waits
immediately after successful start. `STRIX_MM_PF_ASYNC_START=0` restores ordinary
start/finish. Unsupported routes fall back without recording caller events.
Wire payloads, sequence/tags, framing and CRC are unchanged. Pipeline and ordinary
host reuse timing have separate counters; pipeline worker time overlaps other work.
`cancel_pending` poisons the communicator and joins host submission workers; callers
must then drain GPU work before releasing their events or buffers.

Two-node TP2 measurements have identical token IDs in every arm and show
balanced 4096+3844 lone-prefill gains of -2.3 / -2.5 %. The neutral 4096+443
regime is gated off by default. Full prompt-output/state/logit and complete-workload
lifetime qualification remain pending. See the [engine contract and lifetime/qualification procedure](../../minimax-grouped-prefill.md).
