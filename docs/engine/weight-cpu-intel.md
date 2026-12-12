# CPU and Intel weight sources

The weight registry keeps two existing Q8_0 contracts distinct:

| Backend | Canonical arithmetic | Operand and reduction |
|---|---|---|
| CPU | `cpu-q8a8-tree32@1` | Signed Q8 codes, integer dot32, existing scale multiplication and tree32 |
| Intel | `intel-q8a8-f16-ascending@1` | F16-rounded weight and activation operands, ascending FP32 sum |

Intel retains the public policy alias `dense-q8a8-f16-v1`. Its canonical host
reference identity remains separate from the HIP policy bearing that spelling.
The CPU registry and the direct backend select the same Q8 body. AVX2,
AVX-512F/BW and Arm64 NEON widen both signed operands, including -128.
On Arm64 with dot product support, SDOT forms the same integer sum.
Every group keeps its scale order and tree lane. The kernel table reports
`q8_isa`, `q8_dotprod` and `norm_isa` separately. RMSNorm requires FMA for
its strided chains. IQ, trellis and NVFP4 cannot use these Q8 routes.

A feature mask can restrict the instructions the operating system makes
available. Linux Arm64 uses hardware capabilities and the current thread's
SVE vector length. macOS uses the platform feature queries and Windows uses
processor features. An uncompiled or unavailable body stays out of dispatch.
`q8_variant` exposes the optional I8MM pair tile and Linux SVE dot for explicit
comparisons. It returns a null function when the requested body is unavailable.
Both are outside automatic selection pending native workload qualification.

`Q8Storage` owns raw block geometry. `Q8RawSource<CpuTree32>` and
`Q8F16Source<IntelAscending>` supply compile-time operand access. Host adapters
validate logical `[N,K]`, preserve row prefixes/padding through an owning source,
and explicitly prepare a contiguous host binding when requested. They retain
the original storage identity. Preparation never occurs in a numerical loop.

CPU Q8 direct and generic enqueue use one registration and typed argument schema.
Typed ABI v2 retains an immutable prepared binding, validates its source and rejects
raw pointer/stride/prefix disagreement. Legacy raw kernel APIs remain separate.

### Other exact CPU operands

`PackedA8Binding` retains a checked compact mapping or a single owned copy.
`PackedA8Arguments` supplies signed codes in [-127, 127], positive finite
deltas and matching sums per 32 values. Dense Q4_K and Q5_K require complete
256-element blocks. Q5_1 requires complete sets of four 32-element groups.
The explicit identities `cpu-q4k-a8-pair4@1`, `cpu-q5k-a8-pair4@1` and
`cpu-q51-a8-tree4@1` reuse the routed integer rows. Each is exact for its
declared operands. None replaces an existing model weight or legacy Q8 call.

StrixPack CPU projections share the decoded weight across up to four input
rows, with an ascending FMA chain per result. For checked LUT4 and LUT6
matrices, `prepare_rot_lut` applies the existing 256-element rotation once
per input block. Reuse its activation image with `rot_lut_kernel` for one
to 64 input rows of the same width. Only the integer projection of the
already coded matrix is pack-exact. Model tier admission, fitting, serialized
bytes and the separate FP16 evaluation retain their own contracts.

`strix-cpu-packed-a8-tests` checks the packed projections against the scalar
contracts, including partial tiles, invalid inputs and output guards.
`strix-cpu-row-sweep-order-tests` checks the dense chunk and ordered FMA
schedules. `strix-cpu-channel-order-tests` checks recurrent state after
every step and the attention wave merge at both small and large widths.

### Intel execution

Intel's explicitly named `reference_execution_context()` is a host oracle.
Its native context always invokes the existing Intel backend enqueue boundary;
a build without SYCL returns unavailable and never evaluates the host oracle as
an offload fallback. Native source installation retains the vendor runtime's
allocation, event and copy callbacks only when their stream already uses `Queue::impl`.
Dispatch uses the executing context's stream. `prepare_native_q8` prepares compact
Q8 images through the runtime copy callback and shared image cache; each launch
waits for readiness and records last use on that same stream. Queues and activation
USM lifetimes remain caller-owned; prepared bindings retain weight storage.

The Intel cell and SYCL kernel bodies remain unchanged. Mechanical substitution
of their raw addressing is isolated pending authorization under the no-kernel-edit
scope. Host operand traits and wrappers can be qualified without claiming that
this deferred kernel migration has occurred.
The current host fixtures establish preparation/wrapper equivalence, not historical
bitwise preservation. That claim requires the frozen-executable comparisons below.

Configure `tests/wfmt` with Release and `STRIX_WFMT_CAPTURE=OFF` for production
output receipts. `STRIX_WFMT_CAPTURE=ON` adds a diagnostic copy of the existing
CPU lane accumulators immediately before tree32. Freeze both old executables
before changing operand access, then compare new OFF against old OFF and new ON
against old ON using the same compiler, flags and device. The macro is off in
normal builds. OFF receipts do not invent partials. Intel host receipts capture
source bytes, activation codes/scales and outputs; no register or native-device
capture is claimed for its unchanged cell.

`strix-wfmt-host-tests --wfmt-backend-capture DIR` writes both backend record
sets. The dedicated `strix-wfmt-cpu-tests` and `strix-wfmt-intel-tests` accept the
same adapter command for their own records. Pass `--adapter backend` to the
capture kit. All binaries, payloads and receipts remain outside Git.
