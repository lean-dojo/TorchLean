/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Kernel.Function

/-!
# A recording whose instance computes another operation

The recorder records an operation only when its instance computes what the operator computes in
the recording's context. Under a local `Mul Float32` that subtracts, `x * x` at `3` is `0`, not the
`9` of `Op.mul`, and the recording is rejected. With `grad` known only at run time, `Function.run`
elaborates both branches and the gradient branch throws the rejection as an IO error when it runs.
-/

open TorchLean

namespace TorchLeanTest.Verification.Recorder

section
local instance : Mul Float32 := ⟨fun a b => a - b⟩

/-- Multiplication defined as subtraction. -/
def subtractSquare (x : Float32) : Float32 := x * x

/-- `subtractSquare` at `3` through `Function.run`, with gradients when `grad` is true. -/
def subtractAt (grad : Bool) := subtractSquare.run (Tensor.full [1] (3 : Float32)) (grad := grad)

/--
error: recording: the operation
  x * x
does not compute what `TorchLean.Op.mul` computes on `Float32` in the recording's context. An
operation is recorded only when its instance agrees with that context's.
-/
#guard_msgs in
#eval do discard <| subtractAt true
end

end TorchLeanTest.Verification.Recorder
