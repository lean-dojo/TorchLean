/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Controls

/-!
# LibTorch CUDA Device Identity

Readback of which GPU a run used, so that runtime numerical evidence can name the device it was
taken on. `MemoryStats.read` answers how much memory the selected device has, and
`getDeviceCapability` which arithmetic it has; `deviceInfo` answers which device it is.

The record comes from the GPU runtime under the bridge's own device calls (`gpu::identify` in
`csrc/libtorch/gpu.h`), like the device count and compute capability the bridge already reports:
the CUDA driver (`cuDeviceGetName`, `cuDeviceGetAttribute`, `cuDeviceTotalMem` and
`cuDriverGetVersion`), or, in a bridge built for ROCm, the HIP runtime (`hipGetDeviceProperties`
and `hipRuntimeGetVersion`). Each query takes an explicit device index and reads every field of
that device in one native call, so the answer does not depend on which device was selected
earlier, and one record never combines fields of two devices. A read selects no device and, on
CUDA, creates no context. An index outside the visible count fails through `IO`, and so does every
query without LibTorch linked.

Two questions this record does not answer. Which GPU architectures the torch runtime's own kernels
were compiled for is a property of that build, not of the device, and the LibTorch Stable ABI does
not expose it. The kernels TorchLean generates are compiled at run time for the architecture of
the device they run on (`DeviceInfo.architecture`), so they need no such list.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

/-- The device name, its architecture and, in order, its compute capability, multiprocessor count,
core clock in kHz, memory clock in kHz, memory bus width in bits, total memory in bytes and the
release of the driver or runtime. -/
@[never_extract, extern "torchlean_libtorch_device_identity"]
private opaque deviceIdentityRaw (index : UInt32) : IO (String × String × Array UInt64)

/--
Identity of one GPU, as the CUDA driver or the HIP runtime reports it.

`capability` is `10 * major + minor`, as `getDeviceCapability` reads it.
-/
structure DeviceInfo where
  /-- The device index this record was read for. -/
  index : UInt32
  /-- The device name, for example `NVIDIA RTX A4500`. -/
  name : String
  /-- The architecture the generated kernels are compiled for: `sm_86` on CUDA, and on ROCm the
  device's target name with its features, such as `gfx950:sramecc+:xnack-`. -/
  architecture : String
  /-- `10 * major + minor`: `86` on a device of capability 8.6. -/
  capability : Nat
  /-- Multiprocessor count: streaming multiprocessors on CUDA, compute units on ROCm. -/
  multiprocessors : Nat
  /-- Peak core clock in kHz. -/
  clockKHz : Nat
  /-- Peak memory clock in kHz. -/
  memoryClockKHz : Nat
  /-- Global memory bus width in bits. -/
  memoryBusBits : Nat
  /-- Total global memory in bytes. -/
  totalBytes : Nat
  /-- The release of the installed CUDA driver, or on ROCm of the HIP runtime, as
  `1000 * major + 10 * minor`: `13000` for 13.0. -/
  driverVersion : Nat
  deriving Repr, DecidableEq

/--
Read the identity of device `index`.

Fails through `IO` when `index` is outside the visible device count, which is zero without
LibTorch linked.
-/
@[no_expose] def deviceInfo (index : UInt32) : IO DeviceInfo := do
  let count ← deviceCount
  unless index < count do
    throw <| IO.userError s!"LibTorch: CUDA device {index} is outside the visible count {count}"
  let (name, architecture, fields) ← deviceIdentityRaw index
  match fields.toList.map UInt64.toNat with
  | [capability, multiprocessors, clockKHz, memoryClockKHz, memoryBusBits, totalBytes,
      driverVersion] =>
    return { index, name, architecture, capability, multiprocessors, clockKHz, memoryClockKHz,
             memoryBusBits, totalBytes, driverVersion }
  | _ =>
    throw <| IO.userError s!"LibTorch: device identity returned {fields.size} fields, not 7"

/-- The identity of the device selected for the calling thread, `deviceInfo (← currentDevice)`. -/
@[no_expose] def currentDeviceInfo : IO DeviceInfo := do
  deviceInfo (← currentDevice)

namespace DeviceInfo

/--
Peak theoretical memory bandwidth in bytes per second: the memory clock, two transfers per clock,
times the bus width in bytes. A measured bandwidth can then be stated as a fraction of this peak.
Zero when the runtime reports no memory clock or bus width.
-/
def peakBandwidthBytesPerSecond (d : DeviceInfo) : Nat :=
  d.memoryClockKHz * 1000 * 2 * d.memoryBusBits / 8

/-- A release number as it is written: `12080` is `12.8`. -/
def versionString (version : Nat) : String :=
  s!"{version / 1000}.{version % 1000 / 10}"

/-- `numerator / denominator` rounded to the nearest tenth and written with one decimal. -/
def tenths (numerator denominator : Nat) : String :=
  let t := (numerator * 10 + denominator / 2) / denominator
  s!"{t / 10}.{t % 10}"

/-- One line for a benchmark header, for example
`NVIDIA RTX A4500 (device 0, sm_86, 56 SMs, 19.5 GiB, 640 GB/s peak, driver 13.0)`. The peak
bandwidth is left out when the runtime reports none. -/
def format (d : DeviceInfo) : String :=
  let peak := d.peakBandwidthBytesPerSecond
  let bandwidth := if peak == 0 then "" else s!"{(peak + 500000000) / 1000000000} GB/s peak, "
  s!"{d.name} (device {d.index}, {d.architecture}, {d.multiprocessors} SMs, " ++
    s!"{tenths d.totalBytes (1024 * 1024 * 1024)} GiB, {bandwidth}" ++
    s!"driver {versionString d.driverVersion})"

end DeviceInfo

end LibTorch
end TorchLean
