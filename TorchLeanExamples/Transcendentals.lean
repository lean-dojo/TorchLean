/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Function
public import TorchLean.NN.Tactic.Init
public import TorchLean.Tensor.Literal

/-!
# A scaled exponential

`exponential scale` is `x ↦ exp (scale * x)` as an `autograd.TensorFunction` on scalars, for an
integer `scale`. `TorchLean.Op.exp_backward_eq_adjoint` is the theorem over `ℝ` behind its
gradient: at every shape, the forward rule of `Op.exp` has the elementwise multiplication by
`Real.exp x` as its derivative, and the recorded backward rule is the adjoint of that derivative.
Evaluating the backward rule in a floating-point format is a separate rounded computation.
-/

@[expose] public section

namespace TorchLeanExamples.Transcendentals
open TorchLean

/--
$f(x)=e^{\mathrm{scale}\,x}$ for any integer scale.

The default uses the exponential directly, without adding an identity-scale node to the tape.
Other scales are converted through the scalar backend's natural-number and negation operations.
-/
def exponential (scale : Int := 1) : autograd.TensorFunction [] [] :=
  fun x =>
    if scale = 1 then
      Ops.apply .exp (x, ())
    else do
      let u ← Ops.apply .scale
          (x, .data (Ops.dataConst (Tensor.scalar (match scale with
        | .ofNat n => Nat.cast n
        | .negSucc n => -Nat.cast (n + 1)))), ())
      Ops.apply .exp (u, ())

end TorchLeanExamples.Transcendentals
