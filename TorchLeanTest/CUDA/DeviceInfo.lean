/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.CUDA.LibTorch.DeviceInfo
public import TorchLeanTest.Harness

/-!
# Device Identity

Checks of `TorchLean.LibTorch.deviceInfo`.

* `runHost`, in every build: the formatting of a fixed record, with and without a memory clock.
  With no visible device, which is every build without LibTorch, each query is rejected.
* `runDevices`, with LibTorch linked and a device visible: every visible index reports itself with
  a nonempty name and architecture and nonzero capability, multiprocessor count, memory and driver
  release, the capability is `getDeviceCapability`'s, two reads of an index agree,
  `currentDeviceInfo` reads the selected device, and the index at the visible count is rejected.
  On CUDA, the clocks and the memory bus width are nonzero too, the architecture is `sm_` and the
  capability, and the total memory agrees with `MemoryStats.read`.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.DeviceInfo
open TorchLean
open TorchLean.LibTorch
open TorchLeanTest.Harness (refuses)

/-- An RTX A4500 as its driver reports it. -/
def sample : LibTorch.DeviceInfo :=
  { index := 0, name := "NVIDIA RTX A4500", architecture := "sm_86", capability := 86,
    multiprocessors := 56, clockKHz := 1650000, memoryClockKHz := 8001000, memoryBusBits := 320,
    totalBytes := 20990394368, driverVersion := 13000 }

/-- The formatting of `sample`, and of `sample` without a memory clock. -/
def runFormat : IO Unit := do
  unless sample.peakBandwidthBytesPerSecond == 640080000000 do
    throw <| IO.userError
      s!"device identity: peak bandwidth {sample.peakBandwidthBytesPerSecond} B/s"
  let expected :=
    "NVIDIA RTX A4500 (device 0, sm_86, 56 SMs, 19.5 GiB, 640 GB/s peak, driver 13.0)"
  unless sample.format == expected do
    throw <| IO.userError s!"device identity: format gave {sample.format}"
  let unclocked := { sample with memoryClockKHz := 0 }
  unless unclocked.format == "NVIDIA RTX A4500 (device 0, sm_86, 56 SMs, 19.5 GiB, driver 13.0)" do
    throw <| IO.userError s!"device identity: format without a memory clock gave {unclocked.format}"

/-- The formatting, and the rejection of every query when no device is visible. -/
def runHost : IO Unit := do
  runFormat
  if (← deviceCount) == 0 then
    refuses "device identity: device 0 with no visible device" "outside the visible count 0"
      (deviceInfo 0)
    refuses "device identity: the current device with no visible device"
      "outside the visible count 0" currentDeviceInfo
    IO.println "  device identity: queries are rejected with no visible device"

/-- The readback of every visible device. -/
def runDevices : IO Unit := do
  let count ← deviceCount
  let cuda := (← platform).startsWith "CUDA"
  for i in [0:count.toNat] do
    let index := i.toUInt32
    let d ← deviceInfo index
    unless d.index == index && !d.name.isEmpty && !d.architecture.isEmpty && d.capability > 0 &&
        d.multiprocessors > 0 && d.totalBytes > 0 && d.driverVersion > 0 do
      throw <| IO.userError s!"device identity: implausible record for device {i}: {repr d}"
    let (major, minor) ← getDeviceCapability index
    unless d.capability == 10 * major.toNat + minor.toNat do
      throw <| IO.userError
        s!"device identity: capability {d.capability} of device {i}, but getDeviceCapability \
          reads {major}.{minor}"
    if cuda then
      unless d.clockKHz > 0 && d.memoryClockKHz > 0 && d.memoryBusBits > 0 &&
          d.architecture == s!"sm_{d.capability}" do
        throw <| IO.userError s!"device identity: implausible CUDA record for device {i}: {repr d}"
    unless (← deviceInfo index) == d do
      throw <| IO.userError s!"device identity: two reads of device {i} disagree"
    IO.println s!"  {d.format}"
  let current ← currentDeviceInfo
  unless current == (← deviceInfo (← currentDevice)) do
    throw <| IO.userError "device identity: currentDeviceInfo is not the selected device's"
  if cuda then
    let memory ← MemoryStats.read
    unless memory.deviceTotalBytes.toNat == current.totalBytes do
      throw <| IO.userError
        s!"device identity: {current.totalBytes} total bytes, but MemoryStats.read reports \
          {memory.deviceTotalBytes}"
  refuses s!"device identity: device {count}" "outside the visible count" (deviceInfo count)

end TorchLeanTest.CUDA.DeviceInfo
