/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Basic.NNReal.Defs

/-!
# Tolerance

An approximation tolerance `ApproxTol` combines an absolute tolerance in the units of the quantity,
a dimensionless relative tolerance and a multiplier for the whole budget, all nonnegative. It is
independent of any backend, IBP and the rounded reals included. `ApproxTol.bound` uses `max |x| |y|`
as the relative scale, so the bound is symmetric in `x` and `y`.

`ApproxScalar x y eps` is the scalar error predicate `|y - x| ≤ eps` at a real budget. A tolerance
is the budget `t.bound x y`; a tensor tolerance is the budget at the two tensors' norms
(`ApproxTensor`).
-/

@[expose] public section

namespace TorchLean

open scoped Real NNReal

/-- Absolute/relative tolerance with a nonnegative budget multiplier. -/
structure ApproxTol where
  /-- Absolute part of the bound, which is what keeps the tolerance meaningful near zero. -/
  abs : ℝ≥0
  /-- Relative part, multiplied by the maximum magnitude of the compared values. -/
  rel : ℝ≥0
  /-- Multiplier for the whole budget: `1` leaves it unchanged, values above `1` loosen it,
  and values below `1` tighten it. `0` requires exact agreement. -/
  slack : ℝ≥0

namespace ApproxTol

/-- Build a tolerance from reals, clamping negatives to 0 via `Real.toNNReal`. -/
def ofReal (abs rel slack : ℝ) : ApproxTol :=
  { abs := Real.toNNReal abs
    rel := Real.toNNReal rel
    slack := Real.toNNReal slack }

/-- Absolute-only tolerance (relative = 0, slack = 1). -/
def absOnly (eps : ℝ) : ApproxTol :=
  ofReal eps 0 1

end ApproxTol

/-- The error budget `slack * (abs + rel * max |x| |y|)` of a tolerance at `x` and `y`. -/
def ApproxTol.bound (t : ApproxTol) (x y : ℝ) : ℝ :=
  (t.slack : ℝ) * ((t.abs : ℝ) + (t.rel : ℝ) * max (|x|) (|y|))

/-- `ApproxScalar x y eps`: the computed value `y` is within absolute error `eps` of the exact
value `x`. A tolerance `t` is the budget `t.bound x y`. -/
def ApproxScalar (x y eps : ℝ) : Prop :=
  abs (y - x) ≤ eps

/-- The budget before the slack factor, `abs + rel * max |x| |y|`, is nonnegative.

The fields are `NNReal`, so the proof is bookkeeping. `ApproxTol.bound_mono` peels off the slack
factor first and needs this part on its own. -/
theorem ApproxTol.bound_inner_nonneg (t : ApproxTol) (x y : ℝ) :
    0 ≤ (t.abs : ℝ) + (t.rel : ℝ) * max (|x|) (|y|) :=
  add_nonneg t.abs.coe_nonneg
    (mul_nonneg t.rel.coe_nonneg ((abs_nonneg x).trans (le_max_left _ _)))

/-- The error budget is nonnegative, so every value approximates itself within it
(`ApproxScalar.refl`). -/
theorem ApproxTol.bound_nonneg (t : ApproxTol) (x y : ℝ) : 0 ≤ bound t x y := by
  unfold bound
  exact mul_nonneg t.slack.coe_nonneg (bound_inner_nonneg t x y)

/-- The budget is monotone in each tolerance field.

A composite bound can therefore be stated with one loose tolerance that dominates the tolerances
its sub-proofs produce. -/
theorem ApproxTol.bound_mono {t₁ t₂ : ApproxTol} (habs : t₁.abs ≤ t₂.abs) (hrel : t₁.rel ≤ t₂.rel)
    (hslack : t₁.slack ≤ t₂.slack) (x y : ℝ) :
    bound t₁ x y ≤ bound t₂ x y := by
  have hmax : 0 ≤ max (|x|) (|y|) := (abs_nonneg x).trans (le_max_left _ _)
  have hinner : (t₁.abs : ℝ) + (t₁.rel : ℝ) * max (|x|) (|y|) ≤
      (t₂.abs : ℝ) + (t₂.rel : ℝ) * max (|x|) (|y|) :=
    add_le_add (by exact_mod_cast habs) (mul_le_mul_of_nonneg_right (by exact_mod_cast hrel) hmax)
  unfold bound
  refine (mul_le_mul_of_nonneg_right ?_ (bound_inner_nonneg t₁ x y)).trans
    (mul_le_mul_of_nonneg_left hinner t₂.slack.coe_nonneg)
  exact_mod_cast hslack

/-- The budget is symmetric in the compared values, since its scale is `max |x| |y|`.

Scaling by one argument would make a tolerance relation asymmetric and force every proof to fix
which side is the reference value. -/
theorem ApproxTol.bound_comm (t : ApproxTol) (x y : ℝ) : bound t x y = bound t y x := by
  simp [bound, max_comm]

/-- An absolute-only budget is the constant `Real.toNNReal eps`, whatever the compared values. -/
@[simp] theorem ApproxTol.bound_absOnly (eps x y : ℝ) :
    bound (ApproxTol.absOnly eps) x y = (Real.toNNReal eps : ℝ) := by
  simp [bound, ApproxTol.absOnly, ApproxTol.ofReal]

/-- A plain budget `eps` is at most the absolute-only tolerance's budget.

Clamping by `Real.toNNReal` can only raise the budget, so this direction needs no sign hypothesis
on `eps`, while the equality `bound_absOnly_of_nonneg` needs `0 ≤ eps`. -/
theorem ApproxTol.le_bound_absOnly (eps x y : ℝ) : eps ≤ bound (ApproxTol.absOnly eps) x y := by
  rw [bound_absOnly]
  exact Real.le_coe_toNNReal eps

/-- For a nonnegative `eps`, the absolute-only budget is `eps`, so an absolute-only tolerance
bound and the plain `eps` bound are the same statement.

The hypothesis is needed because `ApproxTol.absOnly` stores `Real.toNNReal eps`, which clamps a
negative `eps` to zero: then `ApproxScalar x x ((ApproxTol.absOnly eps).bound x x)` holds while
`ApproxScalar x x eps` fails. -/
theorem ApproxTol.bound_absOnly_of_nonneg {eps : ℝ} (heps : 0 ≤ eps) (x y : ℝ) :
    bound (ApproxTol.absOnly eps) x y = eps := by
  rw [bound_absOnly, Real.coe_toNNReal eps heps]

/-- An approximation within `eps₁` is an approximation within any larger budget `eps₂`. A
tolerance bound loosens with `ApproxTol.bound_mono`. -/
theorem ApproxScalar.mono {x y eps₁ eps₂ : ℝ} (h : ApproxScalar x y eps₁) (hle : eps₁ ≤ eps₂) :
    ApproxScalar x y eps₂ :=
  le_trans h hle

/-- Absolute errors add along a chain, by the triangle inequality.

Composite runtime bounds have this shape: each layer contributes its own `eps`, and the network's
error is the sum. The relative term has no rule this clean, so the composition lemmas are
absolute-only. -/
theorem ApproxScalar.trans {x y z eps₁ eps₂ : ℝ} (hxy : ApproxScalar x y eps₁)
    (hyz : ApproxScalar y z eps₂) : ApproxScalar x z (eps₁ + eps₂) := by
  unfold ApproxScalar at *
  linarith [abs_sub_le z y x]

/-- A product of approximations is within `|x| * eps₂ + |y| * eps₁ + eps₁ * eps₂` of the exact
product, at the magnitudes of the exact values `x` and `y`. The relation is symmetric
(`ApproxScalar.comm`), so the same bound holds at the magnitudes of the approximations.

The cross term `eps₁ * eps₂` is paid once: the identity
`x' * y' - x * y = x * (y' - y) + y * (x' - x) + (x' - x) * (y' - y)` splits the error into the
two propagated terms and their product. -/
theorem ApproxScalar.mul {x y x' y' eps₁ eps₂ : ℝ} (hx : ApproxScalar x x' eps₁)
    (hy : ApproxScalar y y' eps₂) :
    ApproxScalar (x * y) (x' * y') (|x| * eps₂ + |y| * eps₁ + eps₁ * eps₂) := by
  unfold ApproxScalar at *
  rw [show x' * y' - x * y = x * (y' - y) + y * (x' - x) + (x' - x) * (y' - y) by ring]
  refine (abs_add_three _ _ _).trans ?_
  rw [abs_mul, abs_mul, abs_mul]
  exact add_le_add (add_le_add (mul_le_mul_of_nonneg_left hy (abs_nonneg _))
    (mul_le_mul_of_nonneg_left hx (abs_nonneg _)))
    (mul_le_mul hx hy (abs_nonneg _) ((abs_nonneg _).trans hx))

/-- Every value approximates itself at any nonnegative budget, a tolerance's budget
`ApproxTol.bound_nonneg` included. -/
theorem ApproxScalar.refl (x : ℝ) {eps : ℝ} (heps : 0 ≤ eps) : ApproxScalar x x eps := by
  simpa [ApproxScalar] using heps

/-- The relation is symmetric at a fixed budget; a tolerance's budget is symmetric too
(`ApproxTol.bound_comm`). -/
theorem ApproxScalar.comm {x y eps : ℝ} : ApproxScalar x y eps ↔ ApproxScalar y x eps := by
  simp [ApproxScalar, abs_sub_comm]

end TorchLean
