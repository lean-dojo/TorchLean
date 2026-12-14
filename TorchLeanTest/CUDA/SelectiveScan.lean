/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.NN.Tape.Apply
public import TorchLean.Tensor.Layers.StateSpace
public import TorchLeanTest.Harness.CUDA

/-!
# Diagonal selective scan on CUDA

The buffer primitives behind the Mamba/SSM runtime path, `Buffer.selectiveScan` and
`Buffer.selectiveScanBackward` with shared coefficients, one per channel, and with per-step
coefficients, one row per time step, against hand-computed values of the recurrence
`h[t,j] = A[j] * h[t-1,j] + B[j] * X[t,j]`. An empty sequence gives an empty output and zero
gradients of `A`, `B` and `h0`, and an empty state gives an empty output. In each of the four
pairs of layouts of `A` and `B`, the states and the four gradients in binary64 have the bits of
`Tensor.selectiveScan` and `Tensor.selectiveScanBackward` of the same values on the host, and
`Op.selectiveScan` on the CUDA tape has the bits of the CPU tape's value and pullbacks. The checks
run under `scripts/lake.sh -Kcuda=true test`.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace CUDA
namespace SelectiveScan

open LibTorch

-- Shared buffer assertions check tolerances and reject nonfinite values.
open Harness (assertFloatArrayApprox)
open Harness.Gradient (tensorOfArray)

/-- The coefficients `A` (`second := false`) or `B` of the layout checks, of three steps of two
channels: the first row alone when `shared`. -/
def coefficientValues (shared second : Bool) : Array Float :=
  let values := if second then #[1.0, 2.0, 0.5, -1.0, 0.25, 0.5] else
    #[0.5, 0.25, 0.1, 0.75, -1.0, 0.2]
  if shared then values.extract 0 2 else values

/-- The bits of `values`. -/
def bits (values : Array Float) : Array UInt64 :=
  values.map Float.toBits

/-- Checks that `Buffer.selectiveScan` and `Buffer.selectiveScanBackward` in binary64, along the
first axis of `[3, 2]` with nonuniform cotangents, give in each pair of layouts of `A` and `B` the
bits of `Tensor.selectiveScan` and `Tensor.selectiveScanBackward` of the same values: the native
recurrence rounds as the operator's rule does. -/
def checkLayouts : IO Unit := do
  let x := #[2.0, 1.0, 4.0, -2.0, 0.0, 3.0]
  let h0 := #[1.0, -1.0]
  let dy := #[1.0, -2.0, 3.0, 4.0, -1.0, 0.5]
  let upload (values : Array Float) := Buffer.ofFloatArrayIO (FloatArray.mk values) .float64
  let dim : Fin (Shape.rank [3, 2]) := ⟨0, by decide⟩
  let tensorX : Tensor Float [3, 2] ← IO.ofExcept (tensorOfArray x)
  let tensorH0 : Tensor Float [2] ← IO.ofExcept (tensorOfArray h0)
  let tensorDY : Tensor Float [3, 2] ← IO.ofExcept (tensorOfArray dy)
  for sharedA in [true, false] do
    for sharedB in [true, false] do
      let a := coefficientValues sharedA false
      let b := coefficientValues sharedB true
      let tensorA : Tensor Float (Tensor.scanCoefficientShape [3, 2] dim sharedA) ←
        IO.ofExcept (tensorOfArray a)
      let tensorB : Tensor Float (Tensor.scanCoefficientShape [3, 2] dim sharedB) ←
        IO.ofExcept (tensorOfArray b)
      let host := Tensor.selectiveScan dim sharedA sharedB tensorA tensorB tensorX tensorH0
      let (hostA, hostB, hostX, hostH0) :=
        Tensor.selectiveScanBackward dim sharedA sharedB tensorA tensorB tensorX tensorH0 tensorDY
      let layoutA := Buffer.ScanCoefficients.ofShared sharedA
      let layoutB := Buffer.ScanCoefficients.ofShared sharedB
      let (A, B, X, H0, DY) := (← upload a, ← upload b, ← upload x, ← upload h0, ← upload dy)
      let out := Buffer.selectiveScan A B X H0 3 2 layoutA layoutB
      let (dA, dB, dX, dH0) := Buffer.selectiveScanBackward A B X H0 out DY 3 2 layoutA layoutB
      let device := #[out, dA, dB, dX, dH0].map fun v => bits (Buffer.toFloatArray v).data
      let reference := #[Tensor.toArray host, Tensor.toArray hostA,
        Tensor.toArray hostB, Tensor.toArray hostX, Tensor.toArray hostH0].map bits
      unless device == reference do
        throw <| IO.userError (s!"selectiveScan with layouts {repr layoutA} and " ++
          s!"{repr layoutB}: got bits {device}, the operator's rule gives {reference}")

/-- Checks that `Op.selectiveScan` along the first axis of `[3, 2]`, in each pair of layouts of its
coefficients, records on the CUDA tape in binary64 the bits of the CPU tape's rule: the value and
the pullbacks of the four inputs for the cotangent of the value itself. -/
def checkTape : IO Unit := do
  let x := #[2.0, 1.0, 4.0, -2.0, 0.0, 3.0]
  let h0 := #[1.0, -1.0]
  let dim : Fin (Shape.rank [3, 2]) := ⟨0, by decide⟩
  for sharedA in [true, false] do
    for sharedB in [true, false] do
      let a := coefficientValues sharedA false
      let b := coefficientValues sharedB true
      let shapeA := Tensor.scanCoefficientShape [3, 2] dim sharedA
      let shapeB := Tensor.scanCoefficientShape [3, 2] dim sharedB
      let op := Op.selectiveScan dim sharedA sharedB
      let tag := s!"Op.selectiveScan, shared A {sharedA} and shared B {sharedB}, on the CUDA tape"
      let cpu : Result (Array (Array Float)) := do
        let t : TorchLean.Tape (Tape.Value Float) := .empty
        let (t, aId) := TorchLean.Tape.leaf (t := t) (.ofTensor (← tensorOfArray (s := shapeA) a))
        let (t, bId) := TorchLean.Tape.leaf (t := t) (.ofTensor (← tensorOfArray (s := shapeB) b))
        let (t, xId) := TorchLean.Tape.leaf (t := t) (.ofTensor (← tensorOfArray (s := [3, 2]) x))
        let (t, hId) := TorchLean.Tape.leaf (t := t) (.ofTensor (← tensorOfArray (s := [2]) h0))
        let (t, yId, ()) ← TorchLean.Tape.apply t "scan" op (aId, bId, xId, hId, ())
        let some y := t.getValue? yId | throw "no CPU scan value"
        let grads ← TorchLean.Tape.backwardDenseAll t yId y
        let mut values := #[Tensor.toArray y.toSomeTensor.tensor]
        for id in [aId, bId, xId, hId] do
          let some g := grads[id]? | throw "no CPU gradient"
          values := values.push (Tensor.toArray g.toSomeTensor.tensor)
        pure values
      let expected ← IO.ofExcept (cpu.mapError fun e => s!"{tag}: CPU rule: {e}")
      let upload (s : Shape) (values : Array Float) : IO SomeBuffer := do
        pure { shape := s, buffer := ← Buffer.ofFloatArrayIO (FloatArray.mk values) .float64 }
      let leaf := TorchLean.Tape.leaf (V := SomeBuffer)
      let (t, aId) := leaf .empty (← upload shapeA a)
      let (t, bId) := leaf t (← upload shapeB b)
      let (t, xId) := leaf t (← upload [3, 2] x)
      let (t, hId) := leaf t (← upload [2] h0)
      let (t, result) ← LibTorch.Tape.apply t "scan" op (aId, bId, xId, hId, ()) (pure .float64)
      let (y, ()) ← IO.ofExcept result
      let some value := t.getValue? y | throw <| IO.userError s!"{tag}: no value"
      let grads ← IO.ofExcept (TorchLean.Tape.backwardDenseAll t y value)
      let mut device := #[(← Buffer.toFloatArrayIO value.buffer).data]
      for id in [aId, bId, xId, hId] do
        let some g := grads[id]? | throw <| IO.userError s!"{tag}: no gradient"
        device := device.push (← Buffer.toFloatArrayIO g.buffer).data
      unless device.map bits == expected.map bits do
        throw <| IO.userError
          s!"{tag}: got bits {device.map bits}, the CPU tape {expected.map bits}"

/-- Checks `Buffer.selectiveScan` and `Buffer.selectiveScanBackward` with shared and per-step
coefficients against hand-computed values within `1e-5`, the empty sequence and empty state, the
order of the float32 and float64 sums, the signs of the gradients at `dY = -0`, and the four pairs
of layouts against the operator's rule (`checkLayouts`, `checkTape`). -/
def run : IO Unit := do
  IO.println "== CUDA selectiveScan and selectiveScanBackward =="

  let A ← Buffer.ofFloatArrayIO (FloatArray.mk #[0.5, 0.25])
  let B ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0, 2.0])
  let h0 ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0, -1.0])
  let X ← Buffer.ofFloatArrayIO (FloatArray.mk #[
    2.0, 1.0,
    4.0, -2.0,
    0.0, 3.0
  ])

  let out := Buffer.selectiveScan A B X h0 3 2 .shared .shared
  let expected := FloatArray.mk #[
    2.5, 1.75,
    5.25, -3.5625,
    2.625, 5.109375
  ]
  assertFloatArrayApprox "selectiveScan.shared" (Buffer.toFloatArray out) expected (tol := 1e-5)

  let dY ← Buffer.ofFloatArrayIO (FloatArray.mk #[
    1.0, 1.0,
    1.0, 1.0,
    1.0, 1.0
  ])
  let (dA, dB, dX, dH0) := Buffer.selectiveScanBackward A B X h0 out dY 3 2 .shared .shared
  assertFloatArrayApprox "selectiveScanBackward.shared.dA" (Buffer.toFloatArray dA)
    (FloatArray.mk #[10.75, -2.6875]) (tol := 1e-5)
  assertFloatArrayApprox "selectiveScanBackward.shared.dB" (Buffer.toFloatArray dB)
    (FloatArray.mk #[9.5, 1.8125]) (tol := 1e-5)
  assertFloatArrayApprox "selectiveScanBackward.shared.dX" (Buffer.toFloatArray dX)
    (FloatArray.mk #[
      1.75, 2.625,
      1.5, 2.5,
      1.0, 2.0
    ]) (tol := 1e-5)
  assertFloatArrayApprox "selectiveScanBackward.shared.dH0" (Buffer.toFloatArray dH0)
    (FloatArray.mk #[0.875, 0.328125]) (tol := 1e-5)

  let emptyX ← Buffer.ofFloatArrayIO (FloatArray.mk #[])
  let emptyOut := Buffer.selectiveScan A B emptyX h0 0 2 .shared .shared
  if Buffer.size emptyOut != 0 then
    throw <| IO.userError
      s!"selectiveScan.shared empty seq: got size {Buffer.size emptyOut}, expected 0"

  let emptyParam ← Buffer.ofFloatArrayIO (FloatArray.mk #[])
  let zeroStateOut :=
    Buffer.selectiveScan emptyParam emptyParam emptyX emptyParam 3 0 .shared .shared
  if Buffer.size zeroStateOut != 0 then
    throw <| IO.userError
      s!"selectiveScan.shared zero state: got size {Buffer.size zeroStateOut}, expected 0"

  let Avar ← Buffer.ofFloatArrayIO (FloatArray.mk #[
    0.5, 0.25,
    0.1, 0.75,
    -1.0, 0.2
  ])
  let Bvar ← Buffer.ofFloatArrayIO (FloatArray.mk #[
    1.0, 2.0,
    0.5, -1.0,
    0.25, 0.5
  ])
  let Xvar ← Buffer.ofFloatArrayIO (FloatArray.mk #[
    2.0, 1.0,
    4.0, -2.0,
    0.0, 3.0
  ])
  let outVar := Buffer.selectiveScan Avar Bvar Xvar h0 3 2 .perStep .perStep
  let expectedVar := FloatArray.mk #[
    2.5, 1.75,
    2.25, 3.3125,
    -2.25, 2.1625
  ]
  assertFloatArrayApprox "selectiveScan.perStep" (Buffer.toFloatArray outVar) expectedVar
    (tol := 1e-5)

  -- Nonuniform cotangents expose time-index shifts in the variable-coefficient VJP.
  let dyVar ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0, -2.0, 3.0, 4.0, -1.0, 0.5])
  let (daVar, dbVar, dxVar, dhVar) :=
    Buffer.selectiveScanBackward Avar Bvar Xvar h0 outVar dyVar 3 2 .perStep .perStep
  assertFloatArrayApprox "selectiveScanBackward.perStep.dA" (Buffer.toFloatArray daVar)
    (FloatArray.mk #[1.4, -1.075, 10.0, 7.175, -2.25, 1.65625]) (tol := 1e-5)
  assertFloatArrayApprox "selectiveScanBackward.perStep.dB" (Buffer.toFloatArray dbVar)
    (FloatArray.mk #[2.8, 1.075, 16.0, -8.2, 0.0, 1.5]) (tol := 1e-5)
  assertFloatArrayApprox "selectiveScanBackward.perStep.dX" (Buffer.toFloatArray dxVar)
    (FloatArray.mk #[1.4, 2.15, 2.0, -4.1, -0.25, 0.25]) (tol := 1e-5)
  assertFloatArrayApprox "selectiveScanBackward.perStep.dH0" (Buffer.toFloatArray dhVar)
    (FloatArray.mk #[0.7, 0.26875]) (tol := 1e-5)

  let (daEmpty, dbEmpty, dxEmpty, dhEmpty) :=
    Buffer.selectiveScanBackward A B emptyX h0 emptyOut emptyX 0 2 .shared .shared
  for (label, buffer, expected) in [
      ("dA", daEmpty, FloatArray.mk #[0.0, 0.0]),
      ("dB", dbEmpty, FloatArray.mk #[0.0, 0.0]),
      ("dX", dxEmpty, FloatArray.mk #[]),
      ("dH0", dhEmpty, FloatArray.mk #[0.0, 0.0])] do
    assertFloatArrayApprox s!"selectiveScanBackward.shared.empty.{label}"
      (Buffer.toFloatArray buffer) expected (tol := 0.0)

  -- Left to right, `big + -big` cancels before `1` is added. A doubling scan adds `-big + 1`
  -- first, which rounds to `-big`, and returns `0` at the last step.
  for (dtype, big) in [(DType.float32, 67108864.0), (DType.float64, 36028797018963968.0)] do
    let one ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0]) dtype
    let zero ← Buffer.ofFloatArrayIO (FloatArray.mk #[0.0]) dtype
    let inputs ← Buffer.ofFloatArrayIO (FloatArray.mk #[big, -big, 1.0]) dtype
    let states := Buffer.toFloatArray (Buffer.selectiveScan one one inputs zero 3 1 .shared .shared)
    unless states.data.map Float.toBits == #[big, 0.0, 1.0].map Float.toBits do
      throw <| IO.userError s!"selectiveScan.shared ({repr dtype}) order: got {states.data}"

  -- With `A = 0` each adjoint is its cotangent, so the shared `dA` adds `[1, 1, big]` and the
  -- shared `dB` adds `[1, big, -big]`. From `+0` in increasing `t` these give `big + 2` and `+0`.
  -- In reverse time `big + 1` rounds to `big` twice, and `-big + big` cancels before `1` is added.
  for (dtype, big, total) in [(DType.float32, 16777216.0, 16777218.0),
      (DType.float64, 9007199254740992.0, 9007199254740994.0)] do
    let zero ← Buffer.ofFloatArrayIO (FloatArray.mk #[0.0]) dtype
    let one ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0]) dtype
    let inputs ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0, big, -big]) dtype
    let ones ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0, 1.0, 1.0]) dtype
    let states := Buffer.selectiveScan zero one inputs one 3 1 .shared .shared
    let (gradA, gradB, _, _) :=
      Buffer.selectiveScanBackward zero one inputs one states ones 3 1 .shared .shared
    let sums :=
      ((Buffer.toFloatArray gradA).data ++ (Buffer.toFloatArray gradB).data).map Float.toBits
    unless sums == #[total, 0.0].map Float.toBits do
      throw <| IO.userError s!"selectiveScanBackward.shared ({repr dtype}) order: got bits {sums}"

  -- The last adjoint is the last cotangent itself, so `dY = [-0]` reaches `dX` and `dH0` as
  -- `-0`. The shared `dA` and `dB` add it to `+0` and give `+0`.
  let one ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0])
  let negativeZero ← Buffer.ofFloatArrayIO (FloatArray.mk #[-0.0])
  let single := Buffer.selectiveScan one one one one 1 1 .shared .shared
  let (sharedA, sharedB, sharedX, sharedH0) :=
    Buffer.selectiveScanBackward one one one one single negativeZero 1 1 .shared .shared
  let shared := #[sharedA, sharedB, sharedX, sharedH0].map fun b =>
    (Buffer.toFloatArray b).data.map Float.toBits
  unless shared == #[#[0], #[0], #[0x8000000000000000], #[0x8000000000000000]] do
    throw <| IO.userError s!"selectiveScanBackward.shared at dY = -0: got bits {shared}"
  let singleVar := Buffer.selectiveScan one one one one 1 1 .perStep .perStep
  let (stepA, stepB, stepX, stepH0) :=
    Buffer.selectiveScanBackward one one one one singleVar negativeZero 1 1 .perStep .perStep
  let perStep := #[stepA, stepB, stepX, stepH0].map fun b =>
    (Buffer.toFloatArray b).data.map Float.toBits
  unless perStep == #[#[0x8000000000000000], #[0x8000000000000000], #[0x8000000000000000],
      #[0x8000000000000000]] do
    throw <| IO.userError s!"selectiveScanBackward.perStep at dY = -0: got bits {perStep}"

  checkLayouts
  checkTape
  IO.println "== CUDA selectiveScan and selectiveScanBackward: OK =="

end SelectiveScan
end CUDA
end TorchLeanTest
