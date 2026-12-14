/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.DeviceOptimizers

/-!
# The first QR factorization of a process on threads of two devices

SOAP's device step factors its bases with `Buffer.householderQ`, which calls ATen's `geqrf`, and
PyTorch loads the CUDA kernel of `geqrf` with its linear-algebra library on the process's first
call of one of them. Here four threads, two on each of two devices, each with a session of its own
whose two `2 × 3` binary64 parameters are on the thread's device, wait until all four have made
their sessions and then take SOAP's first three steps at once (`DeviceOptimizers.steps`), so that
their first factorizations start together. Every thread must finish, and the bytes of its
parameters and state tensors after every step must be those of the same steps on the first device,
run on the calling thread afterwards.

Only the first factorization of a process loads the library, so `gpu_checks LinalgLoad.run` runs
this in a process of its own; in the CUDA suite an earlier check may have loaded it. The check
needs two visible devices of one compute capability (`Devices.sameComputeCapability`) and is
skipped with a note otherwise. It is a runtime regression test on the devices of the machine that
runs it.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.LinalgLoad
open TorchLean
open TorchLean.LibTorch
open TorchLeanTest.Harness (expect)

/-- `DeviceOptimizers.steps` of `algorithm` on four threads, two on `first` and two on the other
device, each with both parameters on its own device and that device selected, all four steps
starting once every thread has made its session: each thread's device and bytes. -/
def concurrentSteps (algorithm : optim.Algorithm Float) (first : UInt32) :
    IO (List (UInt32 × List ByteArray)) := do
  let homes := [first, Devices.other first, first, Devices.other first]
  let go ← IO.Promise.new (α := Unit)
  let ready ← homes.mapM fun _ => IO.Promise.new (α := Unit)
  let tasks ← (homes.zip ready).mapM fun (home, made) => IO.asTask (prio := .dedicated) do
    try
      withDevice home <| DeviceOptimizers.steps "SOAP" algorithm (home, home) do
        made.resolve ()
        discard <| IO.wait go.result?
    finally
      made.resolve ()
  for made in ready do
    discard <| IO.wait made.result?
  go.resolve ()
  (homes.zip tasks).mapM fun (home, task) => do pure (home, ← IO.ofExcept (← IO.wait task))

/-- Run `concurrentSteps` for SOAP and compare every thread's bytes with the steps on the first
device alone, when two devices of one compute capability are visible. -/
def run : IO Unit := do
  IO.println "=== The first QR factorization of a process on threads of two devices ==="
  if (← deviceCount) < 2 then
    IO.println "  one device visible: QR factorizations on threads of two devices are not checked"
    return
  unless ← Devices.sameComputeCapability do
    IO.println "  the two devices have different compute capabilities: their bytes are not compared"
    return
  let some soap := DeviceOptimizers.algorithms.lookup "SOAP"
    | throw <| IO.userError "linalg load: DeviceOptimizers.algorithms has no SOAP setting"
  let first ← currentDevice
  let results ← concurrentSteps soap first
  let alone ← DeviceOptimizers.steps "SOAP" soap (first, first)
  for (home, bytes) in results do
    expect s!"SOAP's steps on a thread of device {home} differ from the same steps on device \
      {first} alone" (bytes == alone)
  IO.println "  SOAP: three steps on four threads at once, two on each device, with the bytes of \
    the same steps on the first device alone: ok"

end TorchLeanTest.CUDA.LinalgLoad
