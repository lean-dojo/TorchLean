/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Loss
public import TorchLean.NN.Program
public import TorchLean.NN.Session.Optimizer
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLeanTest.Harness.CUDA
public import TorchLean.Tensor.Literal

/-!
# Softmax on CUDA against the CPU tape

Softmax and log-softmax along the last axis of a `[2, 3]` input have the same values and VJPs on
the CPU and CUDA eager tapes, within `2e-3`. On the CUDA tape, a rejected node or upstream gradient
allocates nothing, the forward pass keeps only its input and output, repeated backward passes free
their temporaries, and empty inputs keep their shape and get zero VJPs. Softmax along the interior
axis of a `[2, 2, 2]` input on a CUDA session is compared with `Tensor.softmax` and
`Tensor.softmaxBackward`, and the hard-masked softmax along the last and the interior axis of a
`[2, 2, 3]` input, with rows that allow no entry, with `Tensor.softmax` under the mask and
`Tensor.maskedSoftmaxBackward`. The distillation loss on the CPU and CUDA tapes is the plain sum of
its rows at `.sum`, bit for bit, and their mean at `.mean`, and `2 ^ 1023` at a student row
`[2 ^ 1023, -2 ^ 1023]` against a uniform teacher, whose logit gap overflows.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
open Harness.Gradient (assertTensorApprox)
namespace CUDA
namespace Softmax

open TorchLean.Tensor
open LibTorch

/-- Record one operation on a fresh eager session and return its value and its VJP. -/
def valueAndVJP {s : Shape} (device : Backend.Device) (name : String)
    (op : TensorRef Float s → SessionM Float (TensorRef Float s))
    (x upstream : Tensor Float s) : IO (Tensor Float s × Tensor Float s) := do
  let sess ← Session.create (α := Float) { backend := .maintained device }
  let xRef ← sess.input x (name := some name) (requiresGrad := true)
  let yRef ← op xRef sess
  let y ← sess.getValue yRef
  let grads ← sess.backwardDenseAll yRef upstream
  pure (y, ← Session.grad grads xRef)

/-- Softmax along the interior axis of a `[2, 2, 2]` input on a CUDA session, value and VJP,
against `Tensor.softmax` and `Tensor.softmaxBackward` within `2e-3`. -/
def checkInteriorAxisSession : IO Unit := do
  let s : Shape := [2, 2, 2]
  let x : Tensor Float s :=
    (Tensor.from (#[0, 2, 1, 4, 3, 8, 7, 9] : Array Float)).reshape [2, 2, 2] (by dsimp; decide)
  let upstream : Tensor Float s :=
    (Tensor.from #[1.0, -2.0, 3.0, 4.0, -1.0, 2.0, 5.0, -3.0]).reshape [2, 2, 2] (by dsimp; decide)
  let (actual, gradient) ← valueAndVJP .cuda "interior_axis_input"
    (fun input => Ops.apply (m := SessionM Float) (α := Float)
      (.softmax (s := s) ⟨1, Shape.AxisInBounds.proof⟩) (input, ())) x upstream
  let expected := Tensor.softmax x ⟨1, by decide⟩
  let expectedGradient := Tensor.softmaxBackward x upstream ⟨1, by decide⟩
  assertTensorApprox (s := s) "softmax interior-axis forward" actual
      expected (tol := 2e-3)
  assertTensorApprox (s := s) "softmax interior-axis backward"
      gradient expectedGradient
    (tol := 2e-3)

/-- `Op.maskedSoftmax` along axis `dim` of a `[2, 2, 3]` input on a CUDA session, value and VJP,
against `Tensor.softmax` under the mask and `Tensor.maskedSoftmaxBackward` within `2e-3`. The
blocked entry `50` must not set the maximum of its row. Along the last axis the second row allows no
entry, and along the interior axis the row through `50` allows none, so their values and VJPs are
zero. -/
def checkMaskedSession (dim : Fin (Shape.rank [2, 2, 3])) : IO Unit := do
  let s : Shape := [2, 2, 3]
  let x : Tensor Float s :=
    (Tensor.from #[0.5, 50.0, -1.0, 2.0, 1.0, 3.0, 0.25, -0.5, 4.0, 1.5, 1.5, -2.0]).reshape
      [2, 2, 3] (by dsimp; decide)
  let mask : Tensor Bool s :=
    (Tensor.from #[true, false, true, false, false, false, true, true, true, false, true, false]
      ).reshape [2, 2, 3] (by dsimp; decide)
  let upstream : Tensor Float s :=
    (Tensor.from #[1.0, -2.0, 3.0, 4.0, -1.0, 2.0, 5.0, -3.0, 0.5, 2.0, -4.0, 1.0]).reshape
      [2, 2, 3] (by dsimp; decide)
  let (actual, gradient) ← valueAndVJP .cuda "masked_softmax_input"
    (fun input => Ops.apply (m := SessionM Float) (α := Float) (.maskedSoftmax dim)
      (input, Ops.dataConst (m := SessionM Float) (α := Float) mask, ())) x upstream
  assertTensorApprox (s := s) s!"masked softmax forward along axis {dim}" actual
    (Tensor.softmax x dim (some mask)) (tol := 2e-3)
  assertTensorApprox (s := s) s!"masked softmax backward along axis {dim}" gradient
    (Tensor.maskedSoftmaxBackward x mask upstream dim) (tol := 2e-3)

/-- Softmax along axis 1 of a `[2, 3]` input on an eager session on `device`, value and VJP. -/
def eval (device : Backend.Device) (x upstream : Tensor Float [2, 3]) :
    IO (Tensor Float [2, 3] × Tensor Float [2, 3]) :=
  valueAndVJP device "softmax_input"
    (fun input => Ops.apply (m := SessionM Float) (α := Float)
      (.softmax (s := [2, 3]) ⟨1, Shape.AxisInBounds.proof⟩) (input, ())) x upstream

/-- Log-softmax along axis 1 of a `[2, 3]` input on an eager session on `device`, value and
VJP. -/
def evalLog (device : Backend.Device)
    (x upstream : Tensor Float [2, 3]) :
    IO (Tensor Float [2, 3] × Tensor Float [2, 3]) :=
  valueAndVJP device "log_softmax_input"
    (fun input => Ops.apply (m := SessionM Float) (α := Float)
      (.logSoftmax (s := [2, 3]) ⟨1, Shape.AxisInBounds.proof⟩) (input, ()))
    x upstream

/-- Fails unless `action` returns an error and leaves the live bytes and the counts of native
allocations and buffer wrappers unchanged. -/
def assertRejectedNoAlloc {α : Type} (label : String)
    (action : Unit → IO (Except String α)) : IO Unit := do
  let before ← LibTorch.MemoryStats.read
  let result ← action ()
  let after ← LibTorch.MemoryStats.read
  match result with
  | .ok _ => throw <| IO.userError s!"{label}: unexpectedly accepted invalid input"
  | .error _ => pure ()
  unless after.liveBytes == before.liveBytes && after.allocCount == before.allocCount &&
      after.wrapperAllocCount == before.wrapperAllocCount do
    throw <| IO.userError s!"{label}: allocated before rejecting invalid input"

/-- The VJP closure of `node` itself, without the seed validation of the backward pass around it,
must reject an upstream gradient of the wrong shape and one of the wrong length, allocating
nothing. -/
def checkWrongUpstream (label : String) (s : Shape) (node
    : Tape.Node LibTorch.SomeBuffer) :
    IO Unit := do
  let seed ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk (Array.replicate s.size 2.0))
  Softmax.assertRejectedNoAlloc s!"{label} wrong upstream shape" fun _ =>
    IO.lazyPure fun _ => node.backward { shape := .dim 1 s, buffer := seed }
  discard <| LibTorch.Buffer.releaseIO seed
  let wrongLength ← LibTorch.Buffer.ofFloatArrayIO
    (FloatArray.mk (Array.replicate (s.size + 1) 2.0))
  Softmax.assertRejectedNoAlloc s!"{label} wrong upstream length" fun _ =>
    IO.lazyPure fun _ => node.backward { shape := s, buffer := wrongLength }
  discard <| LibTorch.Buffer.releaseIO wrongLength

/-- Softmax or log-softmax along `axis` of `x` on the CUDA tape. An invalid node and wrong upstream
gradients are rejected without allocating, the output keeps the shape `s`, and after the forward
pass only the input and the output stay live, four bytes an entry each. Three backward passes at
`upstream` match `expected` within `tol` and free their temporaries, and retiring the tape frees
every payload. -/
def checkLifetime (label : String) {s : Shape} (axis : Nat) [Shape.AxisInBounds axis s]
    (logarithmic : Bool) (x upstream expected : Tensor Float s) (tol : Float) : IO Unit := do
  let dim : Fin s.rank := ⟨axis, Shape.AxisInBounds.proof⟩
  let applyOp := fun (tape : Tape LibTorch.SomeBuffer) (xId : Nat) =>
    if logarithmic then
      LibTorch.Tape.apply tape "log_softmax" (.logSoftmax dim) (xId, ()) (pure .float32)
    else LibTorch.Tape.apply tape "softmax" (.softmax dim) (xId, ()) (pure .float32)
  assertRejectedNoAlloc s!"{label} invalid node" fun _ => do
    return (← applyOp Tape.empty 0).2
  let baseline ← LibTorch.MemoryStats.read
  let input ← LibTorch.Buffer.ofFloatArrayIO (x.to FloatArray)
  let (tape, xId) := Tape.leaf Tape.empty
    { shape := s, buffer := input : LibTorch.SomeBuffer }
  let (tape, result) ← applyOp tape xId
  let (yId, ()) ← IO.ofExcept result
  let some node := tape.getNode? yId
    | throw <| IO.userError s!"{label}: missing output node"
  unless node.value.shape == s do
    throw <| IO.userError s!"{label}: output shape changed"
  let output ← LibTorch.Buffer.toFloatArrayIO node.value.buffer
  unless output.size == s.size do
    throw <| IO.userError s!"{label}: output length changed"
  checkWrongUpstream label s node
  let forward ← LibTorch.MemoryStats.read
  unless forward.liveBytes == baseline.liveBytes + (8 * s.size).toUInt64 do
    throw <| IO.userError
      s!"{label}: retained forward scratch ({forward.liveBytes} live bytes)"
  for pass in [0:3] do
    let seed ← LibTorch.Buffer.ofFloatArrayIO (upstream.to FloatArray)
    let gradients ← LibTorch.Tape.backwardSparse tape yId
      { shape := s, buffer := seed } (fun id => id == xId)
    let some gradient := gradients.get? xId
      | throw <| IO.userError s!"{label}: missing input gradient on pass {pass}"
    assertTensorApprox s!"{label} backward {pass}"
      (← Harness.CUDA.someBufferToTensor (s := s) gradient) expected (tol := tol)
    LibTorch.Tape.releaseSparseGrads gradients
    let after ← LibTorch.MemoryStats.read
    unless after.liveBytes == forward.liveBytes do
      throw <| IO.userError s!"{label}: backward retained temporary payloads"
  for node in tape.nodes do
    discard <| LibTorch.Buffer.releaseIO node.value.buffer
    for buffer in node.workspace do
      discard <| LibTorch.Buffer.releaseIO buffer.buffer
  let retired ← LibTorch.MemoryStats.read
  unless retired.liveBytes == baseline.liveBytes do
    throw <| IO.userError s!"{label}: tape retirement retained payloads"

/-- `checkLifetime` on an empty input of shape `s`, whose backward passes give empty, zero VJPs. -/
def checkDegenerate (s : Shape) (axis : Nat) [Shape.AxisInBounds axis s]
    (logarithmic : Bool) : IO Unit :=
  checkLifetime (if logarithmic then "degenerate log_softmax" else "degenerate softmax") axis
    logarithmic (Tensor.full s 7.0) (Tensor.full s 3.0) (Tensor.full s 0.0) 0.0

/-- `Loss.distill` along the class axis of a `[3, 2]` input at `reduction` on an eager session on
`device`: the loss and the student's VJP at the seed one. -/
def distillValueAndVJP (device : Backend.Device) (reduction : Loss.Reduction)
    (student teacher : Tensor Float [3, 2]) : IO (Float × Tensor Float [3, 2]) := do
  let sess ← Session.create (α := Float) { backend := .maintained device }
  let studentRef ← sess.input student (name := some "student") (requiresGrad := true)
  let teacherRef ← sess.input teacher (name := some "teacher")
  let loss ← Loss.distill (m := SessionM Float) (α := Float) 1 studentRef teacherRef reduction sess
  let value ← sess.getValue loss
  let grads ← sess.backwardDenseAll loss (Tensor.scalar 1)
  pure (value.item, ← Session.grad grads studentRef)

/-- `Loss.distill` on `device` at three rows of two classes: teacher logits `[0, -1000]` on every
row, whose second probability underflows to zero, and student logits `[-100.2, 0]` on the first row
and `[0, -1000]` on the other two. The rows' cross-entropies are `100.2`, `0` and `0` in binary64,
so the loss is `100.2` at `.sum`, bit for bit, where a third of it multiplied back by three is
`0x1.90cccccccccccp+6`, one unit below, and `33.4` at `.mean`. The student's VJP is `[-1, 1]` on
the first row and zero on the others at `.sum`, and a third of that at `.mean`, within `1e-12`.
With the first rows `[2 ^ 1023, -2 ^ 1023]` and `[0, 0]` instead, the loss at `.sum` is `2 ^ 1023`,
the weighted gap, where the second student log-probability overflows to `-∞`. -/
def checkDistillReductions (label : String) (device : Backend.Device) : IO Unit := do
  let teacher : Tensor Float [3, 2] := [[0.0, -1000.0], [0.0, -1000.0], [0.0, -1000.0]]
  let student : Tensor Float [3, 2] := [[-100.2, 0.0], [0.0, -1000.0], [0.0, -1000.0]]
  unless ((100.2 : Float) / 3 * 3).toBits != (100.2 : Float).toBits do
    throw <| IO.userError "distill: the rescaled mean no longer differs from the sum"
  let (summed, dSum) ← distillValueAndVJP device .sum student teacher
  let (averaged, dMean) ← distillValueAndVJP device .mean student teacher
  unless summed.toBits == (100.2 : Float).toBits do
    throw <| IO.userError s!"{label} distill .sum is {summed}, expected the binary64 100.2"
  unless averaged.toBits == (33.4 : Float).toBits do
    throw <| IO.userError s!"{label} distill .mean is {averaged}, expected the binary64 33.4"
  assertTensorApprox (s := [3, 2]) s!"{label} distill .sum student VJP" dSum
    [[-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]] (tol := 1e-12)
  assertTensorApprox (s := [3, 2]) s!"{label} distill .mean student VJP" dMean
    [[-1.0 / 3, 1.0 / 3], [0.0, 0.0], [0.0, 0.0]] (tol := 1e-12)
  let far := Float.ofBits 0x7FE0000000000000
  let (gap, _) ← distillValueAndVJP device .sum
    [[far, -far], [0.0, -1000.0], [0.0, -1000.0]] [[0.0, 0.0], [0.0, -1000.0], [0.0, -1000.0]]
  unless gap.toBits == far.toBits do
    throw <| IO.userError s!"{label} distill .sum at the logit gap 2^1024 is {gap}, expected 2^1023"

/-- Runs the checks of this file: CPU against CUDA values and VJPs of softmax and log-softmax
within `2e-3`, `checkLifetime` on them, `checkDegenerate` on `[0]`, `[2, 0]` and `[0, 3]`, and, when
the native runtime is available, `checkInteriorAxisSession`, `checkMaskedSession` along axes 2
and 1, and `checkDistillReductions` on CUDA; `checkDistillReductions` on the CPU always. -/
def run : IO Unit := do
  IO.println "=== CUDA kernel coverage: softmax ==="

  let s : Shape := [2, 3]
  let x : Tensor Float s :=
    (Tensor.from #[
      0.10, -0.20, 0.30,
      0.05,  0.25, -0.15
    ]).reshape [2, 3] (by dsimp; decide)
  let upstream : Tensor Float s := [[1.0, -2.0, 0.5], [0.25, 3.0, -1.0]]
  let (yCpu, dxCpu) ← eval .cpu x upstream
  let (yCuda, dxCuda) ← eval .cuda x upstream

  -- Compare: both sides are binary64, but the CUDA tape runs ATen kernels, so allow a tolerance.
  assertTensorApprox (s := s) "softmax forward" yCuda yCpu (tol := 2e-3)
  assertTensorApprox (s := s) "softmax backward" dxCuda dxCpu (tol := 2e-3)

  let (yLogCpu, dxLogCpu) ← evalLog .cpu x upstream
  let (yLogCuda, dxLogCuda) ← evalLog .cuda x upstream

  assertTensorApprox (s := s) "log_softmax forward" yLogCuda yLogCpu (tol := 2e-3)
  assertTensorApprox (s := s) "log_softmax backward" dxLogCuda dxLogCpu (tol := 2e-3)

  checkLifetime "softmax" (s := [2, 3]) 1 false x upstream
    (Tensor.softmaxBackward x upstream ⟨1, Nat.one_lt_two⟩) 2e-3
  checkLifetime "log_softmax" (s := [2, 3]) 1 true x upstream
    (Tensor.logSoftmaxBackward (Tensor.logSoftmax x ⟨1, Nat.one_lt_two⟩) upstream
      ⟨1, Nat.one_lt_two⟩) 2e-3
  for logarithmic in [false, true] do
    checkDegenerate [0] 0 logarithmic
    checkDegenerate [2, 0] 1 logarithmic
    checkDegenerate [0, 3] 1 logarithmic

  checkDistillReductions "cpu" .cpu
  if (← LibTorch.RuntimeStatus.query) = .nativeAvailable then
    checkInteriorAxisSession
    checkMaskedSession ⟨2, by decide⟩
    checkMaskedSession ⟨1, by decide⟩
    checkDistillReductions "cuda" .cuda

end Softmax
end CUDA
end TorchLeanTest
