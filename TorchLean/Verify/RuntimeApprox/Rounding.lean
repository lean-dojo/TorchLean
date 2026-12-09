/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Tolerance
public import FloatLib.Floats.Formats.Flocq.Theory.Rounding.Core
public import FloatLib.Numerics.ErrorBound
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Topology.MetricSpace.Lipschitz

/-!
# Scalar error propagation

The rounded-real backend rounds each operation with `Flocq.round`, which moves a real by at most
half an ulp (`Flocq.error_bound_ulp`). This module proves `ApproxScalar.round_mul`, the bound for
one rounded multiplication, from the propagated error of `ApproxScalar.mul` and that rounding error.
For rounded addition we apply `FloatLib.Numerics.add_error` directly. Tensor and graph proofs of the
backend reuse these scalar facts. Agreement with an external numerical backend is a separate claim.
-/

@[expose] public section

namespace TorchLean

open scoped Real

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

noncomputable section

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

/-! ## Rounded Multiplication -/

/--
Compositional absolute-error bound for rounded multiplication.

Besides the fresh rounding term for `xhat * yhat`, the budget is the propagated error
`|xhat| * epsy + |yhat| * epsx + epsx * epsy` of `ApproxScalar.mul` at the magnitudes of the
computed operands. It keeps the cross term `epsx * epsy` once, so it is not a first-order-only
estimate, and it needs neither the exact `x` nor `y`.
-/
theorem ApproxScalar.round_mul {x y xhat yhat epsx epsy : ℝ}
    (hx : ApproxScalar x xhat epsx) (hy : ApproxScalar y yhat epsy) :
    ApproxScalar (x * y) (Flocq.round (β := β) (fexp := fexp) rnd (xhat * yhat))
      (abs xhat * epsy + abs yhat * epsx + epsx * epsy +
        ulp β fexp (xhat * yhat) / 2) :=
  (ApproxScalar.comm.1 (ApproxScalar.mul (ApproxScalar.comm.1 hx)
    (ApproxScalar.comm.1 hy))).trans
    (error_bound_ulp (β := β) (fexp := fexp) rnd (xhat * yhat))

end

end TorchLean
