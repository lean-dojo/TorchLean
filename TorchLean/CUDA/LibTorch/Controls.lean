/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

import TorchLean.Tensor.Bytes

/-!
# LibTorch CUDA Runtime Controls

Effectful configuration and readback for TorchLean's LibTorch bridge. The settings are process-wide
requests to the native runtime, so configure them before concurrent runtime work. Neither IEEE
precision nor strict determinism establishes a reference reduction order, correct rounding of every
operation, or bit agreement with FloatLib.

Devices. A buffer stays on the CUDA device it was made on. An operation on buffers runs on their
device, whatever device is selected, and fails when its buffers are on different devices
(`Buffer.toDevice` copies one). The selected device is where a thread makes buffers from host data:
uploads, constants and random tensors. `setDevice` selects it for the process, `setThreadDevice`
for the calling thread until its next selection and `withDevice` for the calling thread during one
action, so several threads can each work on a device of their own.

TorchLean owns its tape and selected local VJPs, and these controls never enable LibTorch autograd.
They keep every native tensor in its hardware dtype and select no FloatLib format. `version` reports
the release of the torch runtime the process loaded, which may be later than the release the
native build is compiled against.

The raw ABI uses setting IDs 0–10: TF32 matmul, TF32 cuDNN convolution, strict determinism, cuDNN
benchmarking, flash SDP, efficient SDP, math SDP, cuDNN SDP, cuDNN enablement, reproducible matrix
products, and convolutions as such products. Public callers use the typed operations below. Setting
and memory-fraction reads, like configuration requests, return native failures through `IO`, and
boolean settings are read back to detect a rejected request. Without LibTorch linked, numeric reads
return zero, raw setting reads reject IDs above 10 and configuration requests fail.

Device timing for TorchLean's profiler (`TorchLean.Profiler`) is in `Timing`. `Timing.mark` records
a timed event on torch's current stream of a device and returns its id; `Timing.resolve` waits for
marks and gives, for each, the time on the host clock of `IO.monoNanosNow` at which the device
reached it, with an error bound, and frees it. Times come from the runtime's elapsed time from a
reference event, the anchor, that the bridge records between two readings of the host clock with
the stream synchronized when a device is marked and none of its marks is outstanding, so taking a
mark then waits for the device. When marks are resolved, a closing reference is recorded the same
way, and each elapsed time is scaled by the host time over the device time between the two
references, which corrects the drift of the device clock. The error is the larger window of the
two references, plus one unit in the last place of each binary32 elapsed time and the runtime's
timer resolution for each (`Reading.error`); a reading without a closing reference is timed from
its anchor alone and says so (`Reading.corrected`). While the device has marks outstanding, each
closing reference becomes the anchor of the marks taken after it, so the elapsed times run from
the latest resolution, and a mark reached before it is timed on the line to it, so all readings
lie on one line through consecutive references. Inside a replay region and while the stream
captures, no mark is taken. While `Timing.setScope` has set a scope, the calling thread records
each export it runs as a native call with marks at its first buffer read and at its end, which
`Timing.calls` takes; a native call never anchors a device, and one on a device with no mark
outstanding is dropped.
`nativeCounter` reads counts of native work: per thread, except the number of outstanding marks.
Every reading is a measurement and nothing about it is proved. Without LibTorch linked no mark is
taken, no call is recorded and the counters read zero.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

/-- The release of the loaded torch runtime, such as `"2.13.0"`, or `"unavailable"` when LibTorch
is not linked. -/
@[never_extract, extern "torchlean_libtorch_version"]
opaque version : IO String

/-- The GPU runtime the bridge is built against and its release, `"CUDA 13.0"` or `"HIP 7.2"`,
which with `version` names the backend of the admission table (`TorchLean.Backend.Admission`), or
`"unavailable"` when LibTorch is not linked. -/
@[never_extract, extern "torchlean_libtorch_platform"]
opaque platform : IO String

/-- Number of CUDA devices visible to the linked runtime, or zero without LibTorch. -/
@[never_extract, extern "torchlean_libtorch_device_count"]
opaque deviceCount : IO UInt32

/-- The compute capability of CUDA device `device` as `10 * major + minor`, or zero. -/
@[never_extract, extern "torchlean_libtorch_compute_capability"]
private opaque getDeviceCapabilityRaw (device : UInt32) : IO UInt32

/-- The compute capability `(major, minor)` of CUDA device `device`, as
`torch.cuda.get_device_capability` returns it: `(8, 0)` on an A100, and `(0, 0)` without LibTorch
or CUDA or for an index outside the visible count. The device is explicit, where torch defaults to
the current one. Results that depend on the device's arithmetic, such as recorded training bits or
the bits of one computation on two devices, are expected to agree only between devices of one
capability, which is what the CUDA tests use this for. -/
@[no_expose] def getDeviceCapability (device : UInt32) : IO (UInt32 × UInt32) := do
  let code ← getDeviceCapabilityRaw device
  pure (code / 10, code % 10)

/-- Index of the device selected for the calling thread: the one `withDevice` selected for it,
else the process's (`setDevice`). This read alone does not establish availability. -/
@[never_extract, extern "torchlean_libtorch_get_device"]
opaque currentDevice : IO UInt32

@[never_extract, extern "torchlean_libtorch_set_device"]
private opaque setDeviceRaw (device : UInt32) : IO Unit

/-- Select device `selection - 1` for the calling thread, or none with `0`, and return the
thread's previous selection in the same encoding. -/
@[never_extract, extern "torchlean_libtorch_set_thread_device"]
private opaque setThreadDeviceRaw (selection : UInt32) : IO UInt32

/-- Select device `selection - 1` for the calling thread, or none with `selection = 0`, and return
the thread's previous selection in the same encoding. A selection above the visible device count
fails before anything is selected. -/
@[no_expose] def setThreadDevice (selection : UInt32) : IO UInt32 := do
  let count ← deviceCount
  unless selection ≤ count do
    throw <| IO.userError s!"LibTorch: device selection {selection} is outside 0 to {count}"
  setThreadDeviceRaw selection

@[never_extract, extern "torchlean_libtorch_get_setting"]
private opaque getSettingRaw (id : UInt32) : IO UInt32

@[never_extract, extern "torchlean_libtorch_set_setting"]
private opaque setSettingRaw (id enabled : UInt32) : IO Unit

@[never_extract, extern "torchlean_libtorch_get_memory_fraction"]
private opaque getMemoryFractionRaw : IO Float

@[never_extract, extern "torchlean_libtorch_set_memory_fraction"]
private opaque setMemoryFractionRaw (fraction : Float) : IO Unit

/-- Wait for the selected CUDA device's work, propagating native errors through `IO`. -/
@[never_extract, extern "torchlean_libtorch_synchronize"]
opaque synchronize : IO Unit

/-- Release unused native allocator cache blocks. Live tensors, saved forward state and library
workspaces such as cuBLAS's keep their memory, so allocated and reserved bytes can stay nonzero. -/
@[never_extract, extern "torchlean_libtorch_empty_cache"]
opaque emptyCache : IO Unit

/-- Restart the peak counters of the CUDA allocator on every device from what is allocated and
reserved there now, so that `LibTorch.MemoryStats.peakAllocatedBytes` and `peakReservedBytes`
measure from this call on. Where `torch.cuda.reset_peak_memory_stats` resets one device, this
resets every device. -/
@[never_extract, extern "torchlean_libtorch_reset_peak_memory"]
opaque resetPeakMemoryStats : IO Unit

@[no_expose] private def getSetting (id : UInt32) : IO Bool := do
  let observed ← getSettingRaw id
  match observed with
  | 0 => pure false
  | 1 => pure true
  | _ => throw <| IO.userError s!"LibTorch: setting {id} returned invalid boolean {observed}"

@[no_expose] private def setSetting (id : UInt32) (enabled : Bool) : IO Unit := do
  setSettingRaw id (if enabled then 1 else 0)
  let observed ← getSetting id
  unless observed == enabled do
    throw <| IO.userError
      s!"LibTorch: setting {id} is {observed} after requesting {enabled}"

/--
Select the process's device: where every thread that is not inside `withDevice` makes buffers from
host data (uploads, constants, random tensors) from now on.

Buffers that exist stay on their device and operations on them run there, so the selection may
change while buffers are alive. The call moves no buffer.
-/
@[no_expose] def setDevice (device : UInt32) : IO Unit := do
  let count ← deviceCount
  unless device < count do
    throw <| IO.userError s!"LibTorch: CUDA device {device} is outside the visible count {count}"
  setDeviceRaw device

/--
Run `action` with `device` selected for the calling thread, and give the thread its previous
selection back afterwards, also when `action` fails.

Only the calling thread is affected: other threads, tasks started by `action` included, keep their
own selection, so threads can work on different devices at once. Buffers made before stay on their
device, and `action` may use them.

The body is exposed, so a proof about a program that runs inside `withDevice` can unfold it; it
selects and restores through `setThreadDevice`.
-/
def withDevice {β : Type} (device : UInt32) (action : IO β) : IO β := do
  let count ← deviceCount
  unless device < count do
    throw <| IO.userError s!"LibTorch: CUDA device {device} is outside the visible count {count}"
  let previous ← setThreadDevice (device + 1)
  try action finally discard <| setThreadDevice previous

/-- Float32 input precision for matrix multiplication or cuDNN convolution. -/
inductive Float32Precision where
  /-- Disable the corresponding TF32 permission, keeping float32 inputs at binary32 precision. -/
  | ieee
  /-- Permit TF32. Whether an operation uses it depends on the selected implementation. -/
  | tf32
  deriving DecidableEq, Repr

@[no_expose] private def setPrecision (id : UInt32) (precision : Float32Precision) : IO Unit :=
  setSetting id (match precision with | .ieee => false | .tf32 => true)

/-- Set the float32 matrix multiplication precision policy and check its readback. -/
@[no_expose] def setMatmulPrecision (precision : Float32Precision) : IO Unit :=
  setPrecision 0 precision

/-- Read the float32 matrix multiplication precision policy that `setMatmulPrecision` sets. -/
@[no_expose] def getMatmulPrecision : IO Float32Precision := do
  return if ← getSetting 0 then .tf32 else .ieee

/-- Set the float32 cuDNN convolution precision policy and check its readback. -/
@[no_expose] def setConvPrecision (precision : Float32Precision) : IO Unit :=
  setPrecision 1 precision

/-- Read whether strict deterministic mode is on: deterministic algorithms enabled and
warning-only mode off. -/
@[no_expose] def getDeterministic : IO Bool :=
  getSetting 2

/--
Request strict deterministic execution, or withdraw the request.

Enabling it makes ATen fail on any operation without a deterministic implementation, selects
deterministic cuDNN algorithms and turns cuDNN benchmarking off. The flat sum then follows the tree
of `LibTorch.reduceSumTree`, and other reductions follow no particular tree. Results may differ
between builds or devices. Keep the setting fixed between an attention forward call and its
backward call.
-/
@[no_expose] def setDeterministic (enabled : Bool) : IO Unit :=
  setSetting 2 enabled

/-- Read whether matrix products use the reproducible kernel. The CUDA tape's entries read it when
they record a node and pass it to `Buffer.bmm` for the value and the pullback, so a node keeps the
kernel of its recording; the CUDA optimizers read it once per step. -/
@[no_expose] def getReproducibleMatmul : IO Bool :=
  getSetting 9

/--
Make the matrix products recorded or stepped from now on (`getReproducibleMatmul`) use the
reproducible kernel (`FloatLib.Numerics.BlockedDot`), in binary32 and binary64: an entry adds the
partial sums of 32-wide blocks of the inner dimension from left to right, each a chain of fused
multiply-adds from zero. A finite or infinite entry's bits then depend only on its row and column
of the operands, not on the shape of the call, on devices whose fused multiply-add and addition are
IEEE 754's. A NaN entry is a NaN in every shape, but its sign and payload may differ, since IEEE
754 does not fix which operand's NaN a result carries. The kernel is slower than cuBLAS.
-/
@[no_expose] def setReproducibleMatmul (enabled : Bool) : IO Unit :=
  setSetting 9 enabled

/-- Read whether convolutions are computed as products over their windows. `Op.conv`'s CUDA entry
reads it when it records a node. -/
@[no_expose] def getReproducibleConv : IO Bool :=
  getSetting 10

/--
Make every grouped convolution that `Op.conv`'s CUDA entry records, with a nonempty output and
kernel row, a matrix product of its windows and its kernel (`TorchLean.LibTorch.ConvWindows`), and
its cotangents such products, instead of cuDNN's convolution; `Buffer.conv` itself stays
cuDNN's. With the reproducible product selected too (`setReproducibleMatmul`), every sum of a
convolution over input features, kernel cells and output features is then a sum of that kernel,
with the bits and the NaN caveat of `setReproducibleMatmul`, and an input entry adds the
cotangents of its windows in the order of the kernel offsets. It needs memory for the windows,
the input copied once per kernel cell, and is slower than cuDNN.
-/
@[no_expose] def setReproducibleConv (enabled : Bool) : IO Unit :=
  setSetting 10 enabled

/-- Read whether cuDNN convolution algorithm benchmarking is enabled. -/
@[no_expose] def getCuDNNBenchmark : IO Bool :=
  getSetting 3

/-- Enable or disable cuDNN convolution benchmarking. Enabling it fails in deterministic mode. -/
@[no_expose] def setCuDNNBenchmark (enabled : Bool) : IO Unit :=
  setSetting 3 enabled

/-- Native scaled-dot-product-attention implementations whose eligibility can be configured. -/
inductive SDPBackend where
  /-- FlashAttention. -/
  | flash
  /-- Memory-efficient attention. -/
  | efficient
  /-- ATen's math implementation, composed of ordinary tensor operations. -/
  | math
  /-- cuDNN attention. -/
  | cuDNN
  deriving DecidableEq, Repr

private def SDPBackend.settingId : SDPBackend → UInt32
  | .flash => 4
  | .efficient => 5
  | .math => 6
  | .cuDNN => 7

/-- Read whether ATen may use the SDP implementation `backend`. -/
@[no_expose] def getSDPEnabled (backend : SDPBackend) : IO Bool :=
  getSetting backend.settingId

/--
Permit or disable one of ATen's SDP implementations.

Permission does not guarantee support for a shape, dtype, device, or mask, and an ATen SDP call
with every eligible implementation disabled fails. TorchLean's attention composes the native
matrix-product and softmax kernels, which these flags do not affect.
-/
@[no_expose] def setSDPEnabled (backend : SDPBackend) (enabled : Bool) : IO Unit :=
  setSetting backend.settingId enabled

/-- Enable or disable cuDNN in the native context. -/
@[no_expose] def setCuDNNEnabled (enabled : Bool) : IO Unit :=
  setSetting 8 enabled

/--
Read the selected device's allocator memory fraction.

The fraction caps the share of the device's total memory that the caching allocator may hold for
this process, live and cached blocks together. Returns zero when LibTorch is not linked. Where
`torch.cuda.get_per_process_memory_fraction` takes a device, this reads the selected one.
-/
@[no_expose] def getPerProcessMemoryFraction : IO Float := do
  let fraction ← getMemoryFractionRaw
  unless fraction.isFinite && 0.0 ≤ fraction && fraction ≤ 1.0 do
    throw <| IO.userError s!"LibTorch: allocator returned invalid memory fraction {fraction}"
  pure fraction

/--
Set the selected device's allocator memory fraction to a finite value in `(0, 1]`.

The fraction caps later allocations by the caching allocator. Live tensors stay allocated, and the
cap reserves no memory against other processes. The limit is a whole number of bytes, so
`getPerProcessMemoryFraction` can read back a slightly different value. Where
`torch.cuda.set_per_process_memory_fraction` takes a device, this sets the selected one's.
-/
@[no_expose] def setPerProcessMemoryFraction (fraction : Float) : IO Unit := do
  unless fraction.isFinite && 0.0 < fraction && fraction ≤ 1.0 do
    throw <| IO.userError "LibTorch: memory fraction must be finite and lie in (0, 1]"
  setMemoryFractionRaw fraction

namespace Timing

/-- The reading of a resolved mark: the time, on the host clock of `IO.monoNanosNow`, at which
device `device` reached the mark, and `error`: the larger window of the anchor and of the closing
reference that `resolve` takes to measure the device clock's rate against the host clock, plus,
for each of the two binary32 elapsed times the reading uses, one unit in the last place and the
runtime's timer resolution (0.5 µs for CUDA's event timer, 1 µs for HIP's). That bounds the
distance from `time` to the true time when the device clock runs at a constant rate between the
two references (`docs/TRUST_BOUNDARIES.md`). Without a closing reference (`corrected` false) the
reading is timed from its anchor alone and its error leaves out the device clock's drift since
the anchor, about 5 parts per million of the elapsed time on an A100. -/
structure Reading where
  /-- The device whose stream reached the mark. -/
  device : UInt32
  /-- When it reached the mark, in nanoseconds of `IO.monoNanosNow`. -/
  time : Nat
  /-- The bound, in nanoseconds, on the distance from `time` to the true time, under the premise
  above. -/
  error : Nat
  /-- Whether a closing reference corrected the drift of the device clock. -/
  corrected : Bool := true
  deriving DecidableEq, Repr

/-- One export that ran while a scope was set on its thread (`setScope`), outside a replay region:
the scope, and the readings of the marks at its first buffer read and at its end, `none` where the
runtime gave no time. -/
structure Call where
  /-- The scope set on the thread while the export ran. -/
  scope : UInt64
  /-- The reading of the mark at the export's first buffer read. -/
  start : Option Reading
  /-- The reading of the mark at the export's end. -/
  stop : Option Reading
  deriving DecidableEq, Repr

@[never_extract, extern "torchlean_profiler_mark"]
private opaque markRaw (selection : UInt32) : IO UInt64

/-- Record a mark on torch's current stream of `device`, by default the device selected for the
calling thread (`currentDevice`), and return its id. It returns `0`, and records nothing, inside a
replay region, while the stream captures, without LibTorch or a device, and when the device has
`2 ^ 16` marks outstanding or the runtime fails (`NativeCounter.droppedMarks` counts these two).
A mark of a device with none outstanding synchronizes its current stream to take the device's
anchor. Each mark costs one event record on the host; it is outstanding until `resolve` frees
it. -/
@[no_expose] def mark (device : Option UInt32 := none) : IO UInt64 :=
  match device with
  | none => markRaw 0
  | some index =>
    if index == UInt32.ofNat (UInt32.size - 1) then
      throw <| IO.userError s!"LibTorch: CUDA device {index} does not exist"
    else markRaw (index + 1)

@[never_extract, extern "torchlean_profiler_resolve"]
private opaque resolveRaw (marks : @& ByteArray) : IO ByteArray

/-- The reading of three little-endian words at `offset`: the time, the error, and the device in
the low 32 bits of the third with bit 32 set when the drift is not corrected; `none` for time
`0`. -/
@[no_expose] private def reading (bytes : ByteArray) (offset : Nat) : Option Reading :=
  let time := (Bytes.uint64LE bytes offset).toNat
  let word := Bytes.uint64LE bytes (offset + 16)
  if time = 0 then none
  else some { time, error := (Bytes.uint64LE bytes (offset + 8)).toNat,
              device := word.toUInt32, corrected := (word >>> 32) &&& 1 == 0 }

/-- Waits for the marks `marks`, returns the reading of each in order, and frees them. An id that is
not an outstanding mark, `0` among them, reads `none`, as does a mark for which the runtime returned
no time. Once the marks of a device complete, a closing reference is recorded on its current stream,
synchronized first, and each mark's elapsed time is scaled by the host time over the device time
from its anchor to that reference, which then anchors the device's later marks while it has marks
outstanding. Every mark should be resolved once, also in a capture that is discarded, since an
outstanding mark keeps its event and its device's reference. -/
@[no_expose] def resolve (marks : Array UInt64) : IO (Array (Option Reading)) := do
  let out ← resolveRaw (Bytes.pushWords .empty 8 UInt64.toNat marks)
  return (Array.range marks.size).map fun i => reading out (24 * i)

@[never_extract, extern "torchlean_profiler_calls"]
private opaque callsRaw (owner : UInt32) : IO ByteArray

/-- Take the native calls recorded under the scopes whose upper 32 bits are `owner`, in the order
they ended, resolving their marks. At most `2 ^ 16` calls wait to be taken; a call past that is not
recorded and counts as dropped. -/
@[no_expose] def calls (owner : UInt32) : IO (Array Call) := do
  let out ← callsRaw owner
  return (Array.range (out.size / 56)).map fun i =>
    { scope := Bytes.uint64LE out (56 * i), start := reading out (56 * i + 8),
      stop := reading out (56 * i + 32) }

/-- Set the calling thread's scope to `id`, `0` for none, and return the scope it replaces. While a
scope is set, each export the thread runs outside a replay region, the outermost of nested native
calls, is recorded as a `Call` with marks at its first buffer read and at its end. An export that
reads no buffer, such as an upload, is not recorded, and one on a device with no mark outstanding
is dropped (`NativeCounter.droppedMarks`), since its marks would synchronize the device to anchor
it. -/
@[never_extract, extern "torchlean_profiler_scope"]
opaque setScope (id : UInt64) : IO UInt64

end Timing

/-- A count of native work. All but `liveMarks` count the calling thread's work since it started,
so their difference over a span is the span's thread's; a call that a replay region replays runs
no export and counts nothing. -/
inductive NativeCounter where
  /-- Generated kernels compiled by the runtime compiler. -/
  | compiles
  /-- Nanoseconds spent in the runtime compiler. -/
  | compileNs
  /-- Generated-kernel lookups that found a loaded module or compiled machine code. -/
  | cacheHits
  /-- Launches of generated kernels. -/
  | launches
  /-- Exports run, a native call inside another counted once. -/
  | calls
  /-- Bytes copied from host to device, counted on the host side. -/
  | uploadBytes
  /-- Bytes copied from device to host, counted on the device side. -/
  | downloadBytes
  /-- Marks and native calls that could not be recorded (`Timing.mark`, `Timing.calls`). -/
  | droppedMarks
  /-- Marks of every thread taken and not yet resolved, native calls' marks included. -/
  | liveMarks
  /-- Device values read on the host, each a wait for the device: copies of device buffers to the
  host and guards' flags read outside a replay's capture or replay. -/
  | hostReads
  /-- CPU 0-dim tensors made for scalar operands, such as the factor of a product by a constant or
  the zero of a comparison with zero. A thread makes one the first time it uses a value in a dtype
  and reuses it for the later calls, up to 256 at a time, so a call that reuses one counts
  nothing. -/
  | scalarOperands
  deriving DecidableEq, Repr

/-- The counter's index in the native ABI, its constructor index. -/
private def NativeCounter.code (c : NativeCounter) : UInt32 := c.ctorIdx.toUInt32

@[never_extract, extern "torchlean_profiler_counter"]
private opaque nativeCounterRaw (which : UInt32) : IO UInt64

/-- Read native counter `c`, zero without LibTorch. -/
@[no_expose] def nativeCounter (c : NativeCounter) : IO Nat :=
  return (← nativeCounterRaw c.code).toNat

end LibTorch
end TorchLean
