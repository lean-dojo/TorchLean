/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Dual.Jet
public import TorchLean.Tensor.Special.Fn

/-!
# Forward-mode special functions

If a scalar type provides the special functions with their partial derivatives of every order
(`TorchLean.SpecialFunctions`), so do its dual numbers. For a multi-index `k`, the order-`k`
partial derivative at dual inputs has as primal the same derivative at the primals, and as tangent
the chain-rule sum over the arguments `i` of the order-`k + Pi.single i 1` derivative at the
primals times the tangent of argument `i`, summed from the left (`SpecialFunctions.leftSum`).
Order `0` is the function itself, whose tangent is the sum of its partial slopes times the input
tangents, as for `erf` in one argument. The slopes of a dual number are again dual numbers whose
tangents carry the next derivatives, so nested dual numbers (`Dual.Nested`) compute every higher
derivative.

Over the reals, wherever the function is smooth, the tangent is the derivative of the order-`k`
partial derivative along the input tangents (`deriv_tangent_eq_fderiv`); past the first argument
this uses Schwarz's theorem to commute the mixed partials (`SpecialFn.hasFDerivAt_deriv`). At order
`0`, differentiability is enough (`SpecialFn.hasFDerivAt_real` with
`SpecialFunctions.leftSum_eq_sum`).

For a special function of one argument, `jet_special_comp` proves the statement at every nesting
depth: where `f` is smooth at `g x` and `g` is `C^n` at `x`, the order-`k` derivative of `f` maps
the jet of `g` to the jet of `f⁽ᵏ⁾ ∘ g`. At `k = 0`, nested duals therefore compute the mixed
derivatives of `f ∘ g` over the reals, and seeding a real input (`jet_special`) gives the jet of `f`
itself. `SpecialFn.contDiffAt_real₁` supplies the smoothness on `SpecialFn.smoothDomain` for every
member.
-/

public section

open scoped ContDiff Topology

namespace TorchLean.Dual

section Instances

variable {α : Type} [Add α] [Mul α] [Zero α] [SpecialFunctions α]

/-- The order-`k` partial derivative of each special function at dual numbers: the primal is the
derivative at the primals, and the tangent is the sum over the arguments `i` of the
order-`k + Pi.single i 1` derivative at the primals times the tangent of argument `i`. -/
instance instSpecial : SpecialFunctions (Dual α) where
  deriv f k x := ⟨SpecialFunctions.deriv f k fun i => (x i).primal,
    SpecialFunctions.leftSum fun i =>
        SpecialFunctions.deriv f (k + Pi.single i 1) (fun j => (x j).primal) * (x i).tangent⟩

/-- The primal of a special function of dual numbers is the function at the primals. -/
@[simp] theorem deriv_primal {n : ℕ} (f : SpecialFn n) (k : Fin n → ℕ) (x : Fin n → Dual α) :
    (SpecialFunctions.deriv f k x).primal = SpecialFunctions.deriv f k fun i => (x i).primal :=
  rfl

/-- The tangent of a special function of dual numbers is the sum of its next derivatives in each
argument at the primals times that argument's tangent. -/
@[simp] theorem deriv_tangent {n : ℕ} (f : SpecialFn n) (k : Fin n → ℕ) (x : Fin n → Dual α) :
    (SpecialFunctions.deriv f k x).tangent = SpecialFunctions.leftSum fun i =>
      SpecialFunctions.deriv f (k + Pi.single i 1) (fun j => (x j).primal) * (x i).tangent :=
  rfl

end Instances

/-- The special functions at every nesting depth, with the scalar's at depth zero. -/
instance instSpecialNested {α : Type} [Storage α] [Context α] [SpecialFunctions α] (n : Nat) :
    SpecialFunctions (Nested α n) :=
  match n with
  | 0 => inferInstanceAs (SpecialFunctions α)
  | n + 1 => @Dual.instSpecial (Nested α n) _ _ _ (instSpecialNested n)

/-- Where the real special function `f` is smooth at `x`, dual numbers at `x` with tangents `dx`
carry the derivative of its order-`k` partial derivative along `dx`. -/
theorem deriv_tangent_eq_fderiv {n : ℕ} (f : SpecialFn n) (k : Fin n → ℕ) {x : Fin n → ℝ}
    (dx : Fin n → ℝ) (h : ContDiffAt ℝ ∞ f.real x) :
    (SpecialFunctions.deriv f k fun i => (⟨x i, dx i⟩ : Dual ℝ)).tangent =
      fderiv ℝ (SpecialFunctions.deriv f k) x dx := by
  rw [deriv_tangent, (SpecialFn.hasFDerivAt_deriv f k h).fderiv, SpecialFunctions.leftSum_eq_sum]
  simp [smul_eq_mul]

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- If the real special function `f` of one argument is smooth at `g x` and `g` is `C^n` at `x`,
its order-`k` derivative maps the jet of `g` to the jet of `f⁽ᵏ⁾ ∘ g`. -/
theorem jet_special_comp {n : Nat} (directions : Fin n → E) (f : SpecialFn 1) (k : Fin 1 → ℕ)
    {g : E → ℝ} {x : E} (hg : ContDiffAt ℝ n g x) (hf : ContDiffAt ℝ ∞ f.real₁ (g x)) :
    jet directions (fun y => SpecialFunctions.deriv f k fun _ => g y) x =
      SpecialFunctions.deriv f k fun _ => jet directions g x := by
  induction n generalizing k g with
  | zero => rfl
  | succ n ih =>
    let v := directions (Fin.last n)
    have hgn : ContDiffAt ℝ n g x := hg.of_le (by simp)
    have hg' : ContDiffAt ℝ n (fun y => fderiv ℝ g y v) x :=
      (hg.fderiv_right (by simp)).clm_apply contDiffAt_const
    have hm : ContDiffAt ℝ 1 (deriv^[k 0] f.real₁) (g x) :=
      (contDiffAt_iterate_deriv hf (k 0)).of_le (by simp)
    have heq : (fun y => fderiv ℝ (fun z => SpecialFunctions.deriv f k fun _ => g z) y v) =ᶠ[𝓝 x]
        fun y => (SpecialFunctions.deriv f (k + Pi.single 0 1) fun _ => g y) * fderiv ℝ g y v := by
      filter_upwards [hg.eventually (by simp),
        hg.continuousAt.tendsto.eventually (hm.eventually (by simp))] with y hgy hmy
      have hd := (SpecialFn.hasDerivAt_deriv f
        (hmy.differentiableAt one_ne_zero)).comp_hasFDerivAt y
          (hgy.differentiableAt (by simp)).hasFDerivAt
      change fderiv ℝ ((fun t => SpecialFunctions.deriv f k fun _ => t) ∘ g) y v = _
      rw [hd.fderiv]
      rfl
    have hm' : ContDiffAt ℝ n
        (fun y => SpecialFunctions.deriv f (k + Pi.single 0 1) fun _ => g y) x := by
      have h := ((contDiffAt_iterate_deriv hf (k 0 + 1)).of_le (by simp)).comp x hgn
      refine h.congr_of_eventuallyEq (Filter.Eventually.of_forall fun y => ?_)
      simp [SpecialFn.deriv_eq_iterate]
    change Dual.mk _ _ = Dual.mk _ _
    congr 1
    · exact ih _ k hgn hf
    · rw [jet_congr _ heq, jet_mul _ hm' hg', ih _ (k + Pi.single 0 1) hgn hf]
      rfl

/-- Where the real special function `f` of one argument is smooth, applying it to a seeded nested
dual number computes its jet. -/
theorem jet_special {n : Nat} (directions : Fin n → ℝ) (f : SpecialFn 1) {x : ℝ}
    (hf : ContDiffAt ℝ ∞ f.real₁ x) :
    jet directions (fun t => SpecialFunctions.deriv f 0 fun _ => t) x =
      SpecialFunctions.deriv f 0 fun _ => Nested.seed directions x := by
  have h := jet_special_comp directions f 0 (g := fun y => y) contDiffAt_id hf
  rw [jet_id] at h
  exact h

end TorchLean.Dual
