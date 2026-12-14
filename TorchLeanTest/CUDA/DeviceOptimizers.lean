/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Optimizer
public import TorchLean.NN.ScalarTrainer.Eager
public import TorchLeanTest.CUDA.Devices
public import TorchLeanTest.Harness

/-!
# Optimizer steps on parameters of two devices

Every optimizer algorithm (`optim.Algorithm`: SGD, momentum SGD, AdaGrad, RMSProp, Adadelta, Adam,
AdamW, Muon and SOAP) updates on the device as the eager CUDA trainer runs it: the device update
that its runtime optimizer returns (`optim.Optimizer.native?`), run by `ScalarTrainer.nativeUpdate`.
Here it updates two `2 × 3` binary64 parameters of one session for three steps, from gradients
uploaded on the parameters' devices, with the parameters on the selected device and on the other
device in each of the four placements, the first device staying selected. After every step each
parameter and each of its state tensors must be on the parameter's device, and their bytes must be
those of the same steps with both parameters on the selected device.

The check needs two visible devices of one compute capability (`Devices.sameComputeCapability`) and
is skipped with a note otherwise. It is a runtime regression test on the devices of the machine
that runs it.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.DeviceOptimizers
open TorchLean
open TorchLean.LibTorch
open TorchLeanTest.Harness (expect)

/-- One setting of every optimizer algorithm, SOAP refreshing its bases at every step. -/
def algorithms : List (String × optim.Algorithm Float) :=
  [ ("SGD", .sgd { lr := 0.1 })
  , ("momentum SGD", .sgd { lr := 0.1, momentum := some 0.9 })
  , ("AdaGrad", .adagrad { lr := 0.1, eps := 1e-10 })
  , ("RMSProp", .rmsprop { lr := 0.01, alpha := 0.99, eps := 1e-8 })
  , ("Adadelta", .adadelta { lr := 1.0, rho := 0.9, eps := 1e-6 })
  , ("Adam", .adam { lr := 0.1, betas := (0.9, 0.999), eps := 1e-8 })
  , ("AdamW", .adamW { lr := 0.1, betas := (0.9, 0.999), eps := 1e-8, weightDecay := 0.05 })
  , ("Muon", .muon { lr := 0.1, momentum := 0.95 })
  , ("SOAP", .soap { lr := 0.1, betas := (0.9, 0.99), eps := 1e-8, weightDecay := 0,
                     preconditionFrequency := 1 }) ]

/-- The state tensors of `history` with the slot of their parameter, slot by slot: Adam's and
AdamW's moments, Muon's momentum buffers, SOAP's moments, statistics and bases, then an entrywise
rule's state tensors. -/
def stateTensors (history : Session.OptimizerState) : IO (List (ℕ × Buffer)) := do
  let adam := (Session.bySlot (← history.adam.get)).flatMap fun (slot, entry) =>
    [(slot, entry.firstMoment), (slot, entry.secondMoment)]
  let muon := Session.bySlot (← history.muon.get)
  let soap := (Session.bySlot (← history.soap.get)).flatMap fun (slot, entry) =>
    ([some entry.firstMoment, some entry.secondMoment, entry.leftStatistic, entry.rightStatistic,
      entry.leftBasis, entry.rightBasis].reduceOption).map (slot, ·)
  let entrywise := (Session.bySlot (← history.entrywise.get)).flatMap fun (slot, tensors) =>
    tensors.toList.map (slot, ·)
  pure (adam ++ muon ++ soap ++ entrywise)

/-- Three steps of `algorithm`'s device update on two `2 × 3` parameters of one session whose
device values are on `homes.1` and `homes.2`, whatever device is selected, from gradients uploaded
on those devices: after every step, the bytes of both parameters and of every state tensor
(`stateTensors`). Each of them must be on its parameter's device. `start` runs once the session,
its parameters and its optimizer are made, before the first step. -/
def steps (name : String) (algorithm : optim.Algorithm Float) (homes : UInt32 × UInt32)
    (start : IO Unit := pure ()) : IO (List ByteArray) := do
  let session ← Session.create (α := Float) { backend := .maintained .cuda }
  let p ← Param.create
    (Tensor.ofFlatFn (s := [2, 3]) fun ⟨index, _⟩ => (index.toFloat + 1) / 7)
  let q ← Param.create
    (Tensor.ofFlatFn (s := [2, 3]) fun ⟨index, _⟩ => ((index + 5).toFloat + 1) / 7)
  let params := [(p, homes.1, 0), (q, homes.2, 5)]
  for (parameter, home, _) in params do
    withDevice home (discard <| Param.getCUDAValue parameter)
  let optimizer : optim.Optimizer Float [[2, 3], [2, 3]] := optim.Optimizer.ofAlgorithm algorithm
  let parameters : ParamList Float [[2, 3], [2, 3]] := .cons p (.cons q .nil)
  let some native := optimizer.native? (← optimizer.init parameters)
    | throw <| IO.userError s!"device optimizers: {name} has no device update"
  let history ← Session.OptimizerState.create
  let mut homeOf : Std.HashMap ℕ UInt32 := {}
  let mut bytes : List ByteArray := []
  start
  for step in [0:3] do
    session.resetTape
    try
      let mut gradients : LibTorch.Tape.SparseGradMap := {}
      for (parameter, home, shift) in params do
        let leaf ← session.use parameter
        homeOf := homeOf.insert leaf.id home
        let data : FloatArray :=
          ⟨(Array.range 6).map fun i => ((i + shift + 7 * step).toFloat * 0.9).sin⟩
        let dtype := Buffer.dtype (← Param.getCUDAValue parameter).buffer
        let buffer ← withDevice home (Buffer.ofFloatArrayIO data dtype)
        gradients := gradients.insert leaf.id { shape := [2, 3], buffer }
      Session.withSparseGrads gradients fun gradients =>
        ScalarTrainer.nativeUpdate session history native gradients
    finally
      session.resetTape
    for (parameter, home, _) in params do
      let value ← Param.getCUDAValue parameter
      expect s!"{name} moved its parameter" (value.buffer.device == home)
      bytes := bytes ++ [← value.buffer.toBytesIO]
    for (slot, tensor) in ← stateTensors history do
      expect s!"{name} moved a state tensor" (homeOf[slot]? == some tensor.device)
      bytes := bytes ++ [← tensor.toBytesIO]
  pure bytes

/-- For every algorithm, `steps` with the parameters on each placement over `first` and the other
device gives the bytes of `steps` with both on `first`; one line per algorithm. -/
def checkPlacements (first : UInt32) : IO Unit := do
  let second := Devices.other first
  for (name, algorithm) in algorithms do
    let here ← steps name algorithm (first, first)
    for homes in [(second, first), (first, second), (second, second)] do
      expect s!"{name} on parameters of devices {homes} differs from both on device {first}"
        ((← steps name algorithm homes) == here)
    IO.println s!"  {name}: three steps with the parameters on each placement over two devices, \
      each parameter and state tensor on its parameter's device with the bytes of both on the \
      first: ok"

/-- Run `checkPlacements` when two devices of one compute capability are visible. -/
def run : IO Unit := do
  IO.println "=== Optimizer steps on two CUDA devices ==="
  if (← deviceCount) < 2 then
    IO.println "  one device visible: optimizer steps on parameters of two devices are not checked"
    return
  unless ← Devices.sameComputeCapability do
    IO.println "  the two devices have different compute capabilities: their bytes are not compared"
    return
  checkPlacements (← currentDevice)

end TorchLeanTest.CUDA.DeviceOptimizers
