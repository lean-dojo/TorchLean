/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Optimizer.GD
public import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Gradient Descent Linear Convergence (Operator Form)

The main convergence theorems for gradient descent here are stated for an operator $g:E\to E$ on a
real inner product space, which is the right abstraction boundary for TorchLean and keeps them
reusable.

If $g$ is

* **$\mu$-strongly monotone** (a.k.a. $\mu$-strongly accretive), and
* **$L$-Lipschitz**,

then the fixed-point iteration

$$
x_{k+1}=x_k-\eta g(x_k)
$$

contracts distances to any root $x^\star$ of $g$, i.e. a point with $g(x^\star)=0$, for a suitable
step size $\eta$.

For gradients, the usual instantiation is $g=\nabla f$. When $f$ is $\mu$-strongly convex and
$L$-smooth, $\nabla f$ is $\mu$-strongly monotone and $L$-Lipschitz. Of these two facts,
`FirstOrderStrongConvex.strongMonotone_gradient` in `TorchLean.NN.Optimizer.GD.StrongConvexity`
proves the strong-monotonicity half from first-order strong convexity, and that module takes the
Lipschitz half as a hypothesis. The theorems here cover the convergence argument
itself and keep its assumptions minimal and reusable. The step-size lemmas at the end of the `GD`
namespace show when `contractionFactor η μ L` lies in `[0, 1)`.

The final `ScalarGD` namespace keeps the one-dimensional quadratic facts as a compact reference
case: they show the same contraction mechanism in the smallest possible setting and connect plain
SGD, L2 regularization, and decoupled weight decay algebraically.
-/

@[expose] public section

namespace TorchLean
namespace optim.GD

open scoped RealInnerProductSpace

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The squared-distance contraction factor from `step_norm_sq_le`. -/
def contractionFactor (η μ : ℝ) (L : NNReal) : ℝ :=
  1 - 2 * η * μ + (η ^ 2) * (L : ℝ) ^ 2

/-- One-step contraction of the squared distance to a root `xStar` of `g`. -/
theorem step_dist_sq_le (η μ : ℝ) (hη : 0 ≤ η) {L : NNReal} (g : E → E)
    (hmono : StrongMonotone (E := E) μ g) (hlip : LipschitzWith L g)
    {xStar x : E} (hxStar : g xStar = 0) :
    ‖step η g x - xStar‖ ^ 2 ≤ contractionFactor η μ L * ‖x - xStar‖ ^ 2 := by
  -- Apply the two-point contraction to `(x, xStar)` and use `g xStar = 0`.
  simpa [contractionFactor, step, hxStar] using
    (step_norm_sq_le (E := E) (η := η) (μ := μ) (hη := hη) (L := L) (g := g)
      hmono hlip x xStar)

/--
Iterated contraction bound in squared norm.

If $\eta\geq 0$ and $q(\eta,\mu,L)\geq 0$, then after $k$ steps we have

$$
\left\lVert \operatorname{step}_\eta(g)^{\,k}(x)-x^\star\right\rVert^2
  \leq q(\eta,\mu,L)^k\lVert x-x^\star\rVert^2.
$$
-/
theorem dist_sq_iterate_le_of_contractionFactor_nonneg (η μ : ℝ) (hη : 0 ≤ η)
    {L : NNReal} (g : E → E)
    (hmono : StrongMonotone (E := E) μ g) (hlip : LipschitzWith L g)
    {xStar x : E} (hxStar : g xStar = 0) (hq : 0 ≤ contractionFactor η μ L) (k : Nat) :
    ‖(step η g)^[k] x - xStar‖ ^ 2 ≤ (contractionFactor η μ L) ^ k * ‖x - xStar‖ ^ 2 := by
  induction k with
  | zero =>
      simp
  | succ k ih =>
      have h1 :
          ‖(step η g)^[Nat.succ k] x - xStar‖ ^ 2
            ≤ contractionFactor η μ L * ‖(step η g)^[k] x - xStar‖ ^ 2 := by
        -- Unfold one step of `^[k]` and apply `step_dist_sq_le`.
        simpa [Function.iterate_succ_apply'] using
          (step_dist_sq_le (E := E) (η := η) (μ := μ) (hη := hη) (L := L) (g := g)
            hmono hlip (x := (step η g)^[k] x) (xStar := xStar) hxStar)
      -- Multiply the induction hypothesis by the contraction factor (using `hq`).
      have h2 :
          contractionFactor η μ L * ‖(step η g)^[k] x - xStar‖ ^ 2
            ≤ contractionFactor η μ L * ((contractionFactor η μ L) ^ k * ‖x - xStar‖ ^ 2) := by
        exact mul_le_mul_of_nonneg_left ih hq
      -- Combine and rewrite powers.
      have := le_trans h1 h2
      -- `q * (q^k * a) = q^(k+1) * a`.
      simpa [pow_succ, mul_assoc, mul_left_comm, mul_comm, Function.iterate_succ_apply'] using this

/--
The contraction factor is strictly below one when `0 < η` and `η * L ^ 2 < 2 * μ`.

The factor minus one is `η * (η * L ^ 2 - 2 * μ)`, so this is exactly the condition for the factor
to be below one once `η > 0`.
For `L > 0` it reads `η < 2 * μ / L ^ 2`, the hypothesis of `contractionFactor_lt_one_of_lt_div`.
-/
theorem contractionFactor_lt_one_of_mul_sq_lt (η μ : ℝ) (L : NNReal) (hη : 0 < η)
    (hstep : η * (L : ℝ) ^ 2 < 2 * μ) :
    contractionFactor η μ L < 1 := by
  have hneg : η * (η * (L : ℝ) ^ 2 - 2 * μ) < 0 :=
    mul_neg_of_pos_of_neg hη (by linarith)
  have hq : contractionFactor η μ L = 1 + η * (η * (L : ℝ) ^ 2 - 2 * μ) := by
    simp only [contractionFactor]
    ring
  linarith

/--
Step-size form of `contractionFactor_lt_one_of_mul_sq_lt`: for `L > 0`, any `η` with
`0 < η < 2 * μ / L ^ 2` gives `contractionFactor η μ L < 1`.
-/
theorem contractionFactor_lt_one_of_lt_div (η μ : ℝ) (L : NNReal) (hL : 0 < (L : ℝ)) (hη : 0 < η)
    (hstep : η < 2 * μ / (L : ℝ) ^ 2) :
    contractionFactor η μ L < 1 := by
  apply contractionFactor_lt_one_of_mul_sq_lt η μ L hη
  have hL2 : 0 < (L : ℝ) ^ 2 := by positivity
  exact (lt_div_iff₀ hL2).mp hstep

/--
The contraction factor is nonnegative whenever `0 ≤ μ ≤ L`.

The proof uses the identity
`contractionFactor η μ L = (1 - η * μ) ^ 2 + η ^ 2 * (L ^ 2 - μ ^ 2)`, in which both summands are
nonnegative, so no sign condition on `η` is needed.
-/
theorem contractionFactor_nonneg_of_le (η μ : ℝ) (L : NNReal) (hμ : 0 ≤ μ) (hμL : μ ≤ (L : ℝ)) :
    0 ≤ contractionFactor η μ L := by
  have hq : contractionFactor η μ L = (1 - η * μ) ^ 2 + η ^ 2 * ((L : ℝ) ^ 2 - μ ^ 2) := by
    simp only [contractionFactor]
    ring
  have hsq : μ ^ 2 ≤ (L : ℝ) ^ 2 := pow_le_pow_left₀ hμ hμL 2
  have h2 : 0 ≤ η ^ 2 * ((L : ℝ) ^ 2 - μ ^ 2) := mul_nonneg (sq_nonneg η) (by linarith)
  rw [hq]
  exact add_nonneg (sq_nonneg _) h2

/--
A strongly monotone and Lipschitz operator on a space with two distinct points has `μ ≤ L`.

The strong-monotonicity constant of such an operator never exceeds its Lipschitz constant, a
standard observation that lets `contractionFactor_nonneg_of_le` apply without a separate `μ ≤ L`
assumption.
-/
theorem StrongMonotone.le_lipschitz {μ : ℝ} {L : NNReal} {g : E → E}
    (hmono : StrongMonotone (E := E) μ g) (hlip : LipschitzWith L g)
    {x y : E} (hxy : x ≠ y) :
    μ ≤ (L : ℝ) := by
  have hpos : 0 < ‖x - y‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hxy)
  have h1 : μ * ‖x - y‖ ^ 2 ≤ ⟪x - y, g x - g y⟫ := hmono x y
  have h2 : ⟪x - y, g x - g y⟫ ≤ ‖x - y‖ * ‖g x - g y‖ := real_inner_le_norm _ _
  have h3 : ‖g x - g y‖ ≤ (L : ℝ) * ‖x - y‖ := by
    simpa [dist_eq_norm] using hlip.dist_le_mul x y
  have h4 : μ * ‖x - y‖ ^ 2 ≤ (L : ℝ) * ‖x - y‖ ^ 2 := by
    have h5 : ‖x - y‖ * ‖g x - g y‖ ≤ ‖x - y‖ * ((L : ℝ) * ‖x - y‖) :=
      mul_le_mul_of_nonneg_left h3 (norm_nonneg _)
    have h6 : ‖x - y‖ * ((L : ℝ) * ‖x - y‖) = (L : ℝ) * ‖x - y‖ ^ 2 := by ring
    linarith
  have hsq : 0 < ‖x - y‖ ^ 2 := by positivity
  exact le_of_mul_le_mul_right h4 hsq

/--
Linear convergence of gradient descent under a step-size condition.

Assuming `0 ≤ μ ≤ L`, `0 < η`, and `η * L ^ 2 < 2 * μ`, the contraction factor satisfies
`0 ≤ contractionFactor η μ L < 1` and the iterates converge linearly to any root `xStar` of `g`.
-/
theorem dist_sq_iterate_le_of_step_size (η μ : ℝ) {L : NNReal} (g : E → E)
    (hmono : StrongMonotone (E := E) μ g) (hlip : LipschitzWith L g)
    {xStar x : E} (hxStar : g xStar = 0)
    (hμ : 0 ≤ μ) (hμL : μ ≤ (L : ℝ)) (hη : 0 < η) (hstep : η * (L : ℝ) ^ 2 < 2 * μ) (k : Nat) :
    ‖(step η g)^[k] x - xStar‖ ^ 2 ≤ (contractionFactor η μ L) ^ k * ‖x - xStar‖ ^ 2 ∧
        contractionFactor η μ L < 1 :=
  ⟨dist_sq_iterate_le_of_contractionFactor_nonneg (E := E) (η := η) (μ := μ)
      (hη := le_of_lt hη) (L := L)
      (g := g) hmono hlip (xStar := xStar) (x := x) hxStar
          (contractionFactor_nonneg_of_le η μ L hμ hμL) k,
    contractionFactor_lt_one_of_mul_sq_lt η μ L hη hstep⟩

/-- Gradient-descent iterates tend to a supplied root when the squared-distance factor lies in
`[0, 1)`. No completeness assumption is needed: the limit is already given. -/
theorem tendsto_iterate_of_contractionFactor_lt_one (η μ : ℝ) (hη : 0 ≤ η) {L : NNReal} (g : E → E)
    (hmono : StrongMonotone μ g) (hlip : LipschitzWith L g)
    {xStar x : E} (hxStar : g xStar = 0) (hq : 0 ≤ contractionFactor η μ L)
    (hq1 : contractionFactor η μ L < 1) :
    Filter.Tendsto (fun k : ℕ => (step η g)^[k] x) Filter.atTop (nhds xStar) := by
  have hbound := (tendsto_pow_atTop_nhds_zero_of_lt_one hq hq1).mul_const (‖x - xStar‖ ^ 2)
  have hs : Filter.Tendsto (fun k : ℕ => ‖(step η g)^[k] x - xStar‖ ^ 2)
      Filter.atTop (nhds 0) :=
    squeeze_zero (fun _ => sq_nonneg _)
      (dist_sq_iterate_le_of_contractionFactor_nonneg η μ hη g hmono hlip hxStar hq)
      (by simpa using hbound)
  rw [tendsto_iff_norm_sub_tendsto_zero]
  simpa [Function.comp_def] using (Real.continuous_sqrt.tendsto 0).comp hs

end optim.GD

namespace optim.ScalarGD

/-!
## The scalar quadratic case

The lemmas below describe gradient descent on the one-dimensional quadratic objective

$$
L(x)=\frac12(x-\mathrm{target})^2,
$$

whose gradient is $x-\mathrm{target}$. In this case TorchLean's optimizer equations reduce
directly to the standard convergence facts. The inner-product-space theorems above are the general
version for tensor and vector models.
-/

/-- Gradient of $\frac12(x-\mathrm{target})^2$. -/
def quadraticGrad {α : Type} [Sub α] (target x : α) : α :=
  x - target

/-- One scalar gradient-descent step on the quadratic objective. -/
def step {α : Type} [Sub α] [Mul α] (lr target x : α) : α :=
  x - lr * quadraticGrad target x

/-- The optimum is a fixed point of the scalar quadratic gradient-descent update. -/
theorem step_self {α : Type} [CommRing α] (lr target : α) :
    step lr target target = target := by
  unfold step quadraticGrad
  ring

/--
One scalar quadratic gradient-descent step multiplies the current error by $1-\mathrm{lr}$.

For ordered fields, this is the usual starting point for contraction proofs when
$0<\mathrm{lr}<2$.
-/
theorem step_sub_target {α : Type} [CommRing α] (lr target x : α) :
    step lr target x - target = (1 - lr) * (x - target) := by
  unfold step quadraticGrad
  ring

/-- One SGD step with the L2 regularizer $\frac{\lambda}{2}x^2$ adds $\lambda x$ to the gradient. -/
def stepL2 {α : Type} [Sub α] [Mul α] [Add α] (lr lambda grad x : α) : α :=
  x - lr * (grad + lambda * x)

/--
For plain SGD, L2 regularization and decoupled weight decay coincide at the update level.

For a scalar parameter, adding $\lambda x$ to the gradient produces the same update as multiplying
the parameter by $1-\mathrm{lr}\lambda$ and then taking the plain gradient step. Adaptive
optimizers need separate treatment, and `TorchLean.NN.Optimizer.AdamW` proves that
AdamW with zero weight decay gives Adam's parameter update at every scalar type.

This is Proposition 1 of Loshchilov and Hutter (2019), "Decoupled Weight Decay Regularization",
ICLR 2019, arXiv:1711.05101, for one scalar. Their $\alpha$ is `lr` and their eq. (1) decay
$\lambda$ is `lr * lambda`, so our `lambda` is their $\lambda'=\lambda/\alpha$. `ring` proves it.
-/
theorem stepL2_eq_decoupledWeightDecay {α : Type} [CommRing α]
    (lr lambda grad x : α) :
    stepL2 lr lambda grad x = (1 - lr * lambda) * x - lr * grad := by
  unfold stepL2
  ring

/--
On the one-dimensional quadratic, if $0<\mathrm{lr}<2$ and $x\neq\mathrm{target}$, then one GD
step contracts the error in absolute value.

It is the scalar version of the operator-level contraction theorem above.
-/
theorem abs_step_sub_target_lt (lr target x : ℝ) (h0 : 0 < lr) (h2 : lr < 2) (hne : x ≠ target) :
    |step lr target x - target| < |x - target| := by
  have herr : step lr target x - target = (1 - lr) * (x - target) :=
    step_sub_target (α := ℝ) lr target x
  have habs : |1 - lr| < (1 : ℝ) := by
    have hlt1 : 1 - lr < 1 := by linarith
    have hgtm1 : -1 < 1 - lr := by linarith
    exact abs_lt.mpr ⟨hgtm1, hlt1⟩
  have hz : x - target ≠ 0 := by
    intro h
    apply hne
    linarith
  have hxpos : 0 < |x - target| := abs_pos.mpr hz
  calc
    |step lr target x - target|
        = |(1 - lr) * (x - target)| := by simp [herr]
    _ = |1 - lr| * |x - target| := by simp [abs_mul]
    _ < 1 * |x - target| := by
          have := (mul_lt_mul_of_pos_right habs hxpos)
          simpa [one_mul] using this
    _ = |x - target| := by simp

end optim.ScalarGD
end TorchLean
