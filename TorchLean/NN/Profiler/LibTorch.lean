/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Capture
public import TorchLean.Tensor.Op.Work
public import TorchLean.CUDA.LibTorch.Buffer

/-!
# The Profiler on TorchLean's Operators and Devices

What TorchLean adds to the profiler's runtime (`TorchLean.Profiler.Capture`), which by itself runs
in any Lean program:

- `libTorch` is the `Device` of the LibTorch bridge: marks on torch's current stream of the
  device selected for the calling thread (`LibTorch.Timing`, `LibTorch.currentDevice`), native
  scopes and native calls, the counts of exports run and of dropped marks,
  `LibTorch.synchronize`, the allocator meter `memoryMeter`, the native-work meter `nativeMeter`,
  and a description of the devices used (the GPU platform and each device's compute capability).
  Importing this module installs it, so captures in any program that imports it can time
  TorchLean's CUDA sessions, as their `DeviceTiming` setting says.
- `op` is the span of one operator of the eager `Ops` instance. Its key is the operator's wire
  tag, with the shapes of its ports (`shapesTag`) under `Settings.shapes`, and its event carries
  the operator's static cost (`Op.work`: FLOPs, transcendental evaluations and, when the scalar
  size is known, the bytes of its ports; `workTail`).

The LibTorch readings are measurements, trusted as `docs/TRUST_BOUNDARIES.md` describes.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

/-- The stamp of a LibTorch reading. -/
def Stamp.ofReading (r : LibTorch.Timing.Reading) : Stamp :=
  { device := r.device, time := r.time, error := r.error, corrected := r.corrected }

/-- The allocator counters around a span: the allocated and reserved bytes it added, and the
allocator's peak allocated bytes at its end. That peak is the process's since it started, or since
the allocator's own reset, not the span's; the allocator is never reset here, since a reset acts
on every device. It reads only these three fields (`LibTorch.MemoryStats.readAllocator`), one at a
time, and neither the driver's free memory (`cuMemGetInfo`) nor TorchLean's ownership counters. -/
def memoryMeter : Meter where
  start := do
    let (allocated, reserved, _) ← LibTorch.MemoryStats.readAllocator
    pure { read := do
      let (allocated', reserved', peak) ← LibTorch.MemoryStats.readAllocator
      let delta (after before : UInt64) : Int := after.toNat - (before.toNat : Int)
      return [(.allocatedBytes, delta allocated' allocated),
        (.reservedBytes, delta reserved' reserved), (.peakAllocatedBytes, peak.toNat)] }

/-- The counts of native work of the calling thread over a span (`LibTorch.nativeCounter`):
generated kernels compiled, time in the runtime compiler, cache hits, launches of generated
kernels, exports run (`nativeCalls`), and bytes copied from host to device and back. A span's
difference is the work of its own thread. -/
def nativeMeter : Meter where
  start := do
    let counted : List (Counter × LibTorch.NativeCounter) :=
      [(.compiles, .compiles), (.compileNs, .compileNs), (.cacheHits, .cacheHits),
        (.launches, .launches), (.nativeCalls, .calls), (.uploadBytes, .uploadBytes),
        (.downloadBytes, .downloadBytes)]
    let before ← counted.mapM fun (_, n) => LibTorch.nativeCounter n
    pure { read := do
      let after ← counted.mapM fun (_, n) => LibTorch.nativeCounter n
      return (counted.zip (after.zip before)).map fun ((c, _), (a, b)) => (c, (a : Int) - b) }

/-- The devices `used` of the bridge, for summaries: the GPU runtime and each device's index and
compute capability, `""` when none was used, so a capture without device time never starts the
GPU runtime for it. -/
def describeDevices (used : List Nat) : IO String := do
  if used.isEmpty then return ""
  let caps ← used.mapM fun i => do
    let (major, minor) ← LibTorch.getDeviceCapability i.toUInt32
    pure s!"device {i} capability {major}.{minor}"
  return s!"{← LibTorch.platform}, {", ".intercalate caps}"

/-- The device of the LibTorch bridge: marks on torch's current stream of the calling thread's
device (`LibTorch.Timing.mark`, whose id holds the device in bits 16 to 31, and
`LibTorch.currentDevice`), their resolution, the native scopes and calls of each export, the
calling thread's exports run (`NativeCounter.calls`, at least one for each call recorded) and
dropped marks, `LibTorch.synchronize`, `memoryMeter`, `nativeMeter` and `describeDevices`. -/
def libTorch : Device where
  mark := LibTorch.Timing.mark
  deviceOf id := ((id >>> 16) &&& 0xffff).toUInt32
  current := LibTorch.currentDevice
  resolve ids := return (← LibTorch.Timing.resolve ids).map (·.map Stamp.ofReading)
  setScope := LibTorch.Timing.setScope
  calls owner := return (← LibTorch.Timing.calls owner).map fun c =>
    { scope := c.scope, start := c.start.map Stamp.ofReading, stop := c.stop.map Stamp.ofReading }
  dropped := LibTorch.nativeCounter .droppedMarks
  callsRun := LibTorch.nativeCounter .calls
  synchronize := LibTorch.synchronize
  memory := memoryMeter
  counters := nativeMeter
  describe := describeDevices

initialize Device.install libTorch

/-- The tag of an operator's port shapes: the input shapes, then the output shapes. -/
def shapesTag (ins outs : List Port) : String :=
  s!"{ins.map (·.shape)} -> {outs.map (·.shape)}"

/-- The fields an operator span of cost `work` from the ports `ins` to `outs` adds to its event:
its FLOPs, its transcendentals, and, when a scalar takes `scalarBytes > 0` bytes, the bytes of its
input and output ports (`Port.bytes`). -/
def workTail (ins outs : List Port) (work : Op.Work) (scalarBytes : Nat) : Event.Tail :=
  let bytes (ps : List Port) : Int := ((ps.map (·.bytes scalarBytes)).sum : Nat)
  { flops := work.flops
    counters := (.transcendentals, (work.transcendentals : Int)) ::
      if scalarBytes = 0 then [] else [(.inputBytes, bytes ins), (.outputBytes, bytes outs)] }

/-- Run `action`, operator `tag` from the ports `ins` to `outs`, as an operator span: its key is
`tag` with the tags `tags ()` and, under `Settings.shapes`, the ports' shapes, `node` names the
tape node its result produced, and its event carries the static cost `work ()` (`workTail`, with
the bytes of a scalar `scalarBytes`, `0` when they are not known). On a device session
(`device`) it measures device time under `Granularity.op` and `Granularity.native`. The thunks
run only while the calling thread records into a capture with `Settings.ops`, `work` after the
span's stop reading; otherwise this reads one native word (`anyActive`; also the registry while
another thread records) and runs `action`. -/
@[inline] def op {β : Type} (tag : String) (ins outs : List Port) (tags : Unit → Tags)
    (work : Unit → Op.Work) (action : IO β) (node : β → Option Nat) (device : Bool := false)
    (scalarBytes : Nat := 0) : IO β := do
  if !(← anyActive) then return ← action
  let some slot ← registered | action
  let settings := slot.capture.settings
  if !settings.ops then return ← action
  let tags := if settings.shapes then Tags.merge [(.shapes, shapesTag ins outs)] (tags ())
    else tags ()
  spanIn slot { kind := .op, name := tag, tags } action .none none
    (fun r => { workTail ins outs (work ()) scalarBytes with node := r.bind node })
    (marks := device && settings.timing.ops) (native := device && settings.timing.native)

end Profiler
end TorchLean
