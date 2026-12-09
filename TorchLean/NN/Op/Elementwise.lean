/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

import TorchLean.NN.Op.Pointwise.Basic
public import TorchLean.NN.Tactic.OpDeriv
public import TorchLean.Tensor.Op.Table.Elementwise
public import TorchLean.Tensor.Elementwise.Real

/-!
# Derivatives of the elementwise operators of several inputs, the roots and GELU

Certificates that the stored backward of `Op.lerp`, `Op.addcmul`, `Op.fma`, `Op.mulDiv`,
`Op.addcdiv`, `Op.hypot`, `Op.cbrt`, `Op.gelu`, `Op.mulDivTangent` and `Op.mulDivJet` is the adjoint
of the Fréchet derivative of the real forward, and `convention` certificates that give the stored
backward of `Op.sqrt` and `Op.rsqrt` at every real input.
Over `ℝ` the first seven forwards are `a + w (b - a)`, `x + v a b`, `x y + z`, `x y / z`,
`x + v (a / b)`, `√(a² + b²)` and `∛x` at every entry. We register these forms with
`@[op_deriv_simps]`, and `op_deriv` proves the certificates from them.

`lerp`, `addcmul` and `fma` are polynomial, so their certificates hold at every input, and
`mulDiv` is differentiable where no entry of its divisor is zero. So is `mulDivTangent`, whose real
forward is `da b / c + a db / c - dc (a b / c) / c`. `addcdiv` is
differentiable in its three inputs exactly where `v = 0` or every entry of the divisor is nonzero,
in its first input and in its second input alone at every input, and in its divisor alone exactly
where `v = 0` or each coordinate has a nonzero divisor or a zero numerator. Its stored pullbacks
at a zero divisor entry are `δ`, `0` and `0` by Lean's `a / 0 = 0`, an infinity or a NaN in a
binary format, and a `convention` certificate records them at every input. `hypot` is
differentiable exactly where no coordinate has both entries zero. Its stored pullback is zero at
such a coordinate, and a `convention` certificate records the stored pullback at every input.

`Op.mulDivJet k` reads the coefficients of `a`, `b` and `c` in `k` square-zero variables, its
`3 * 2 ^ k` inputs, and its real forward is the coefficient of their product in `a b / c`
(`Numeric.CoefficientTree.mulDivTop`). Its pullback to input `i` is the jet of order `k + 1` at the
inputs followed by the tangent that is `δ` at input `i` and zero at the others. Where the constant
coefficient of `c`, input `2`, is nonzero at every entry, the forward is differentiable in all its
inputs together and the pullback is the adjoint of the derivative. The proof carries the derivative
of every coefficient through the tree operations, so the tangent of the jet of order `k` along `v`
is the jet of order `k + 1` at the inputs followed by `v`. At `k = 2` the forward is
`Context.mulDivTangentJVP`, which is the tree expression where the divisor is nonzero.

The real cube root `cbrt` has the derivative `1 / (3 ∛x²)` off zero
(`hasDerivAt_cbrt`) and none at zero (`not_differentiableAt_cbrt_zero`).
So `Op.cbrt` is differentiable exactly where no entry is zero. Its stored pullback over the reals
is zero at a zero entry, which a `convention` certificate records. In a binary format it is
`δ / 0` there, an infinity or a NaN.

`TorchLean.NN.Op.Pointwise.Everywhere` certifies `Op.gelu` at each formula separately, and the
certificate here holds at both. GELU is differentiable at every input.
`TorchLean.NN.Op.Pointwise.Domain` certifies the derivatives of `Op.sqrt` at both policies and of
`Op.rsqrt`, where no entry is zero.
Over the reals the stored backward of `Op.sqrt` is `δ / (2 √x)` at every input and policy, zero at
zero, where the root has no derivative, which a `convention` certificate records. The real
`(√x)⁻¹` of `Op.rsqrt` is zero at zero and below and is not continuous at zero, and a `convention`
certificate records its stored backward at every input.
-/

@[expose] public section

open Filter Topology

namespace TorchLean

attribute [op_deriv_simps] Context.lerp_real Context.hypot_real Context.mulDiv_real
  Context.mulDivSquare_real Context.mulDivTangent_real Context.mulDivTangentBackwardDivisor_real
  Context.mulDivTangentJVP_real

namespace Tensor

variable {s : Shape}

/-- Over the reals, `lerp a b w` is `a + w * (b - a)`. -/
@[op_deriv_simps] theorem lerp_real (a b w : Tensor ℝ s) : lerp a b w = a + w * (b - a) :=
  Tensor.ext fun c => by
    simp only [lerp_apply, Context.lerp_real, Tensor.add_apply, Tensor.mul_apply, sub_apply]

/-- Over the reals, `addcmul x a b v` is `x + v • (a * b)`. -/
@[op_deriv_simps] theorem addcmul_real (x a b : Tensor ℝ s) (v : ℝ) :
    addcmul x a b v = x + v • (a * b) :=
  Tensor.ext fun c => by
    simp only [addcmul_apply, Context.addcmul, Tensor.add_apply, Tensor.smul_apply,
      Tensor.mul_apply, smul_eq_mul, mul_assoc]

/-- Over the reals, the fused multiply-add of each triple of entries is `x * y + z`. -/
@[op_deriv_simps] theorem zipWith3_fma_real (x y z : Tensor ℝ s) :
    zipWith3 FMA.fma x y z = x * y + z :=
  Tensor.ext fun c => by
    simp only [zipWith3_apply, Tensor.add_apply, Tensor.mul_apply]
    rfl

/-- Over the reals, `Algebraic.mulDiv` of each triple of entries is `x * y / z`. -/
@[op_deriv_simps] theorem zipWith3_mulDiv_real (x y z : Tensor ℝ s) :
    zipWith3 Algebraic.mulDiv x y z = x * y / z :=
  Tensor.ext fun c => by
    simp only [zipWith3_apply, Context.mulDiv_real, Tensor.div_apply, Tensor.mul_apply]

/-- Over the reals, `mulDivTangent a b c da db dc` is
`da * b / c + a * db / c - dc * (a * b / c) / c` at every entry. -/
@[op_deriv_simps] theorem mulDivTangent_real (a b c da db dc : Tensor ℝ s) :
    mulDivTangent a b c da db dc = da * b / c + a * db / c - dc * (a * b / c) / c :=
  Tensor.ext fun i => by
    simp only [mulDivTangent_apply, Context.mulDivTangent_real, Tensor.add_apply, sub_apply,
      Tensor.mul_apply, Tensor.div_apply]
    ring

/-- Over the reals, `mulDivTangentBackwardDivisor g a b c da db dc` is
`g * ((dc + dc) * (a * b / c) / c / c - (da * b + a * db) / c / c)` at every entry. -/
@[op_deriv_simps] theorem mulDivTangentBackwardDivisor_real (g a b c da db dc : Tensor ℝ s) :
    mulDivTangentBackwardDivisor g a b c da db dc =
      g * ((dc + dc) * (a * b / c) / c / c - (da * b + a * db) / c / c) :=
  Tensor.ext fun i => by
    simp only [mulDivTangentBackwardDivisor_apply, Context.mulDivTangentBackwardDivisor_real,
      Tensor.add_apply, sub_apply, Tensor.mul_apply, Tensor.div_apply]
    ring

/-- Over the reals, `addcdiv x a b v` is `x + v • (a / b)`. -/
@[op_deriv_simps] theorem addcdiv_real (x a b : Tensor ℝ s) (v : ℝ) :
    addcdiv x a b v = x + v • (a / b) :=
  Tensor.ext fun c => by
    simp only [addcdiv_apply, Context.addcdiv, Tensor.add_apply, Tensor.smul_apply,
      Tensor.div_apply, smul_eq_mul]

/-- Over the reals, `hypot a b` is `√(a * a + b * b)` at every entry. -/
@[op_deriv_simps] theorem hypot_real (a b : Tensor ℝ s) :
    hypot a b = map Real.sqrt (a * a + b * b) :=
  Tensor.ext fun c => by
    simp only [hypot_apply, Context.hypot_real, Tensor.map_apply, Tensor.add_apply,
      Tensor.mul_apply]

/-- Over the reals, the stored pullbacks of `hypot a b` are `g a / hypot a b` and
`g b / hypot a b`, zero at a coordinate where both entries are zero. -/
@[op_deriv_simps] theorem hypotBackward_real (a b g : Tensor ℝ s) :
    hypotBackward a b g = (g * a / hypot a b, g * b / hypot a b) := by
  have h : ∀ x r u : ℝ, Numeric.hypotBackward x r u = u * x / r := fun x r u => by
    unfold Numeric.hypotBackward
    split_ifs with hr hs
    · rw [beq_iff_eq.mp hr, div_zero, zero_mul]
    · rfl
    · exact absurd rfl hs
  exact Prod.ext
    (Tensor.ext fun c => by
      simp only [hypotBackward, zipWith3_apply, h, Tensor.div_apply, Tensor.mul_apply,
        hypot_apply])
    (Tensor.ext fun c => by
      simp only [hypotBackward, zipWith3_apply, h, Tensor.div_apply, Tensor.mul_apply,
        hypot_apply])

/-- Over the reals, the entrywise quotient `y / z` is `y` times the entrywise inverse of `z`,
with `0⁻¹ = 0`. -/
theorem div_eq_mul_map_inv (y z : Tensor ℝ s) : y / z = y * map (·⁻¹) z :=
  Tensor.ext fun c => by
    simp only [Tensor.div_apply, Tensor.mul_apply, Tensor.map_apply, div_eq_mul_inv]

end Tensor

/-- The cube of the real cube root of `x` is `x`. -/
theorem cbrt_pow_three (x : ℝ) : cbrt x ^ 3 = x := by
  have h (y : ℝ) (hy : 0 ≤ y) : (y ^ (1 / 3 : ℝ)) ^ 3 = y := by
    rw [one_div]
    exact_mod_cast Real.rpow_inv_natCast_pow hy three_ne_zero
  unfold cbrt
  split_ifs with hx
  · rw [Odd.neg_pow (by decide : Odd 3), h _ (by linarith), neg_neg]
  · exact h _ (not_lt.mp hx)

/-- The real cube root of zero is zero. -/
@[simp] theorem cbrt_zero : cbrt 0 = 0 := by
  simp [cbrt]

/-- The real cube root is zero only at zero. -/
theorem cbrt_ne_zero {x : ℝ} (hx : x ≠ 0) : cbrt x ≠ 0 := fun h =>
  hx (by rw [← cbrt_pow_three x, h]; norm_num)

/-- Off zero the real cube root `y` of `x` has the derivative `1 / (3 y²)`. -/
theorem hasDerivAt_cbrt {x : ℝ} (hx : x ≠ 0) :
    HasDerivAt cbrt (1 / 3 * (1 / (cbrt x * cbrt x))) x := by
  have hy := cbrt_ne_zero hx
  have hcube := cbrt_pow_three x
  rcases hx.lt_or_gt with h | h
  · have he : cbrt =ᶠ[𝓝 x] fun t => -(-t) ^ (1 / 3 : ℝ) :=
      (eventually_lt_nhds h).mono fun t ht => ite_eq_left ht
    have hd := ((Real.hasDerivAt_rpow_const (p := 1 / 3) (Or.inl (by linarith : -x ≠ 0))).comp x
      (hasDerivAt_neg x)).neg
    refine (hd.congr_of_eventuallyEq he).congr_deriv ?_
    have hc : cbrt x = -(-x) ^ (1 / 3 : ℝ) := ite_eq_left h
    rw [Real.rpow_sub (by linarith), Real.rpow_one, ← neg_neg ((-x) ^ (1 / 3 : ℝ)), ← hc]
    have : -x = -(cbrt x ^ 3) := by rw [hcube]
    rw [this]
    field_simp
  · have he : cbrt =ᶠ[𝓝 x] fun t => t ^ (1 / 3 : ℝ) :=
      (eventually_gt_nhds h).mono fun t ht => ite_eq_right (not_lt.mpr ht.le)
    have hd := Real.hasDerivAt_rpow_const (p := 1 / 3) (Or.inl h.ne')
    refine (hd.congr_of_eventuallyEq he).congr_deriv ?_
    have hc : cbrt x = x ^ (1 / 3 : ℝ) := ite_eq_right (not_lt.mpr h.le)
    rw [Real.rpow_sub h, Real.rpow_one, ← hc]
    nth_rewrite 2 [← hcube]
    field_simp

/-- The real cube root has no derivative at zero. -/
theorem not_differentiableAt_cbrt_zero : ¬ DifferentiableAt ℝ cbrt 0 := fun h => by
  have hid : (fun t => cbrt t ^ 3) = id := funext cbrt_pow_three
  have h3 := h.hasDerivAt.fun_pow 3
  rw [hid] at h3
  have := h3.unique (hasDerivAt_id 0)
  simp at this

namespace Numeric.CoefficientTree

/-! ## The jets of `a b / c` -/

/-- The scalar of a tree in no variables. -/
private def treeScalar : Coefficients ℝ 0 → ℝ
  | .scalar a => a

/-- The coefficients of a tree without its last variable. -/
private def treeLow {n : Nat} : Coefficients ℝ (n + 1) → Coefficients ℝ n
  | .dual a _ => a

/-- The coefficients of a tree at its last variable. -/
private def treeHigh {n : Nat} : Coefficients ℝ (n + 1) → Coefficients ℝ n
  | .dual _ b => b

/-- `T'` is the derivative of the tree-valued `T` at `x`, coefficient by coefficient. -/
private def TreeDeriv {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (x : E) :
    (n : Nat) → (E → Coefficients ℝ n) → (E → Coefficients ℝ n) → Prop
  | 0, T, T' => ∃ L : E →L[ℝ] ℝ, (∀ v, treeScalar (T' v) = L v) ∧
      HasFDerivAt (fun y => treeScalar (T y)) L x
  | n + 1, T, T' => TreeDeriv x n (fun y => treeLow (T y)) (fun v => treeLow (T' v)) ∧
      TreeDeriv x n (fun y => treeHigh (T y)) (fun v => treeHigh (T' v))

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {x : E}

private theorem TreeDeriv.congr {n : Nat} {T T' S S' : E → Coefficients ℝ n}
    (h : TreeDeriv x n T T') (e : ∀ y, T y = S y) (e' : ∀ v, T' v = S' v) :
    TreeDeriv x n S S' :=
  (funext e : T = S) ▸ (funext e' : T' = S') ▸ h

private theorem add_add_add_comm_tree : ∀ {n : Nat} (a b c d : Coefficients ℝ n),
    add (add a b) (add c d) = add (add a c) (add b d)
  | 0, .scalar a, .scalar b, .scalar c, .scalar d => congrArg _ (add_add_add_comm a b c d)
  | _ + 1, .dual a a', .dual b b', .dual c c', .dual d d' =>
      congrArg₂ Coefficients.dual (add_add_add_comm_tree a b c d)
        (add_add_add_comm_tree a' b' c' d')

private theorem sub_sub_add_swap_tree : ∀ {n : Nat} (h a b c : Coefficients ℝ n),
    sub (sub h (add a b)) c = sub (sub h (add c b)) a
  | 0, .scalar h, .scalar a, .scalar b, .scalar c => congrArg Coefficients.scalar (by ring)
  | _ + 1, .dual h h', .dual a a', .dual b b', .dual c c' =>
      congrArg₂ Coefficients.dual (sub_sub_add_swap_tree h a b c)
        (sub_sub_add_swap_tree h' a' b' c')

section Parts

variable {n : Nat} (a b : Coefficients ℝ (n + 1)) (p q : Coefficients ℝ 0)

private theorem treeScalar_add : treeScalar (add p q) = treeScalar p + treeScalar q := by
  cases p; cases q; rfl
private theorem treeScalar_sub : treeScalar (sub p q) = treeScalar p - treeScalar q := by
  cases p; cases q; rfl
private theorem treeScalar_mul : treeScalar (mul p q) = treeScalar p * treeScalar q := by
  cases p; cases q; rfl
private theorem treeScalar_div : treeScalar (div p q) = treeScalar p / treeScalar q := by
  cases p; cases q; rfl
private theorem treeScalar_eq_primal : treeScalar p = primal p := by
  cases p; rfl
private theorem treeLow_add : treeLow (add a b) = add (treeLow a) (treeLow b) := by
  cases a; cases b; rfl
private theorem treeHigh_add : treeHigh (add a b) = add (treeHigh a) (treeHigh b) := by
  cases a; cases b; rfl
private theorem treeLow_sub : treeLow (sub a b) = sub (treeLow a) (treeLow b) := by
  cases a; cases b; rfl
private theorem treeHigh_sub : treeHigh (sub a b) = sub (treeHigh a) (treeHigh b) := by
  cases a; cases b; rfl
private theorem treeLow_mul : treeLow (mul a b) = mul (treeLow a) (treeLow b) := by
  cases a; cases b; rfl
private theorem treeHigh_mul : treeHigh (mul a b) =
    add (mul (treeHigh a) (treeLow b)) (mul (treeLow a) (treeHigh b)) := by
  cases a; cases b; rfl
private theorem treeLow_div : treeLow (div a b) = div (treeLow a) (treeLow b) := by
  cases a; cases b; rfl
private theorem treeHigh_div : treeHigh (div a b) =
    div (sub (treeHigh a) (mul (div (treeLow a) (treeLow b)) (treeHigh b))) (treeLow b) := by
  cases a; cases b; rfl
private theorem primal_treeLow : primal (treeLow a) = primal a := by
  cases a; rfl

end Parts

private theorem treeDeriv_add : ∀ {n : Nat} {T S T' S' : E → Coefficients ℝ n},
    TreeDeriv x n T T' → TreeDeriv x n S S' →
      TreeDeriv x n (fun y => add (T y) (S y)) (fun v => add (T' v) (S' v))
  | 0, _, _, _, _, ⟨L, hL, h⟩, ⟨M, hM, h'⟩ =>
      ⟨L + M, fun v => by rw [treeScalar_add, hL, hM]; rfl,
        (h.add h').congr_of_eventuallyEq (Eventually.of_forall fun y => treeScalar_add _ _)⟩
  | _ + 1, _, _, _, _, ⟨hl, hh⟩, ⟨hl', hh'⟩ =>
      ⟨(treeDeriv_add hl hl').congr (fun _ => (treeLow_add _ _).symm)
          (fun _ => (treeLow_add _ _).symm),
        (treeDeriv_add hh hh').congr (fun _ => (treeHigh_add _ _).symm)
          (fun _ => (treeHigh_add _ _).symm)⟩

private theorem treeDeriv_sub : ∀ {n : Nat} {T S T' S' : E → Coefficients ℝ n},
    TreeDeriv x n T T' → TreeDeriv x n S S' →
      TreeDeriv x n (fun y => sub (T y) (S y)) (fun v => sub (T' v) (S' v))
  | 0, _, _, _, _, ⟨L, hL, h⟩, ⟨M, hM, h'⟩ =>
      ⟨L - M, fun v => by rw [treeScalar_sub, hL, hM]; rfl,
        (h.sub h').congr_of_eventuallyEq (Eventually.of_forall fun y => treeScalar_sub _ _)⟩
  | _ + 1, _, _, _, _, ⟨hl, hh⟩, ⟨hl', hh'⟩ =>
      ⟨(treeDeriv_sub hl hl').congr (fun _ => (treeLow_sub _ _).symm)
          (fun _ => (treeLow_sub _ _).symm),
        (treeDeriv_sub hh hh').congr (fun _ => (treeHigh_sub _ _).symm)
          (fun _ => (treeHigh_sub _ _).symm)⟩

private theorem treeDeriv_mul : ∀ {n : Nat} {T S T' S' : E → Coefficients ℝ n},
    TreeDeriv x n T T' → TreeDeriv x n S S' →
      TreeDeriv x n (fun y => mul (T y) (S y)) (fun v => add (mul (T' v) (S x)) (mul (T x) (S' v)))
  | 0, T, S, _, _, ⟨L, hL, h⟩, ⟨M, hM, h'⟩ =>
      ⟨treeScalar (S x) • L + treeScalar (T x) • M,
        fun v => by
          rw [treeScalar_add, treeScalar_mul, treeScalar_mul, hL, hM]
          simp only [FunLike.coe_add, Pi.add_apply, FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
          ring,
        ((h.mul h').congr_of_eventuallyEq
          (Eventually.of_forall fun y => treeScalar_mul _ _)).congr_fderiv
          (by rw [add_comm])⟩
  | _ + 1, T, S, T', S', ⟨hl, hh⟩, ⟨hl', hh'⟩ =>
      ⟨(treeDeriv_mul hl hl').congr (fun _ => (treeLow_mul _ _).symm)
          (fun _ => by rw [treeLow_add, treeLow_mul, treeLow_mul]),
        (treeDeriv_add (treeDeriv_mul hh hl') (treeDeriv_mul hl hh')).congr
          (fun _ => (treeHigh_mul _ _).symm)
          (fun _ => by
            rw [treeHigh_add, treeHigh_mul, treeHigh_mul, add_add_add_comm_tree])⟩

private theorem treeDeriv_div : ∀ {n : Nat} {T S T' S' : E → Coefficients ℝ n},
    TreeDeriv x n T T' → TreeDeriv x n S S' → primal (S x) ≠ 0 →
      TreeDeriv x n (fun y => div (T y) (S y))
        (fun v => div (sub (T' v) (mul (div (T x) (S x)) (S' v))) (S x))
  | 0, T, S, _, _, ⟨L, hL, h⟩, ⟨M, hM, h'⟩, hS => by
      rw [← treeScalar_eq_primal] at hS
      refine ⟨(treeScalar (S x))⁻¹ • L - (treeScalar (T x) / treeScalar (S x) ^ 2) • M,
        fun v => ?_, ?_⟩
      · rw [treeScalar_div, treeScalar_sub, treeScalar_mul, treeScalar_div, hL, hM]
        simp only [FunLike.coe_sub, Pi.sub_apply, FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
        field_simp
      · have hi := (hasFDerivAt_inv hS).comp x h'
        refine ((h.mul hi).congr_of_eventuallyEq (Eventually.of_forall fun y => by
          change treeScalar (div (T y) (S y)) = treeScalar (T y) * (treeScalar (S y))⁻¹
          rw [treeScalar_div, div_eq_mul_inv])).congr_fderiv ?_
        ext v
        simp only [FunLike.coe_add, Pi.add_apply, FunLike.coe_smul, Pi.smul_apply,
          FunLike.coe_sub, Pi.sub_apply, smul_eq_mul, ContinuousLinearMap.comp_apply,
          ContinuousLinearMap.toSpanSingleton_apply, Function.comp_apply]
        field_simp
        ring
  | _ + 1, T, S, T', S', ⟨hl, hh⟩, ⟨hl', hh'⟩, hS => by
      have hS' : primal (treeLow (S x)) ≠ 0 := by rwa [primal_treeLow]
      have hq := treeDeriv_div hl hl' hS'
      refine ⟨hq.congr (fun _ => (treeLow_div _ _).symm)
          (fun _ => by rw [treeLow_div, treeLow_sub, treeLow_mul, treeLow_div]), ?_⟩
      have hn := treeDeriv_sub hh (treeDeriv_mul hq hh')
      refine (treeDeriv_div hn hl' hS').congr (fun _ => (treeHigh_div _ _).symm) (fun _ => ?_)
      rw [treeHigh_div, treeHigh_sub, treeHigh_mul, treeLow_sub, treeLow_mul, treeHigh_div,
        treeLow_div, sub_sub_add_swap_tree]

private theorem treeDeriv_top : ∀ {n : Nat} {T T' : E → Coefficients ℝ n},
    TreeDeriv x n T T' → ∃ L : E →L[ℝ] ℝ, (∀ v, top (T' v) = L v) ∧
      HasFDerivAt (fun y => top (T y)) L x
  | 0, T, T', ⟨L, hL, h⟩ => by
      have e : ∀ a : Coefficients ℝ 0, top a = treeScalar a := fun a => by cases a; rfl
      exact ⟨L, fun v => by rw [e, hL], by simpa only [e] using h⟩
  | n + 1, T, T', ⟨_, hh⟩ => by
      have e : ∀ a : Coefficients ℝ (n + 1), top a = top (treeHigh a) := fun a => by
        cases a; rfl
      obtain ⟨L, hL, h⟩ := treeDeriv_top hh
      exact ⟨L, fun v => by rw [e, hL], by simpa only [e] using h⟩

private theorem treeDeriv_ofFn {N : Nat} {x : Fin N → ℝ} : ∀ (n : Nat) (e : Fin (2 ^ n) → Fin N),
    TreeDeriv x n (fun y => ofFn n fun j => y (e j)) (fun v => ofFn n fun j => v (e j))
  | 0, e => ⟨ContinuousLinearMap.proj (e 0), fun _ => rfl, hasFDerivAt_apply (e 0) x⟩
  | n + 1, e =>
      ⟨treeDeriv_ofFn n fun j => e ⟨j, by have := j.isLt; rw [Nat.pow_succ]; omega⟩,
        treeDeriv_ofFn n fun j => e ⟨2 ^ n + j, by have := j.isLt; rw [Nat.pow_succ]; omega⟩⟩

private theorem primal_ofFn {α : Type} : ∀ (n : Nat) (f : Fin (2 ^ n) → α),
    primal (ofFn n f) = f ⟨0, Nat.two_pow_pos n⟩
  | 0, _ => rfl
  | n + 1, _ => primal_ofFn n _

/-- The trees of `mulDivTop (k + 1)` at the inputs followed by their tangents: the trees of the
inputs, each with the tree of its tangents along the last variable. -/
private theorem ofFn_mulDivJetInputs {k : Nat} (x v : Fin (3 * 2 ^ k) → ℝ) (w : Nat) (hw : w < 3) :
    (ofFn (k + 1) fun j => Context.mulDivJetInputs x v ⟨3 * j + w, by have := j.isLt; omega⟩) =
      .dual (ofFn k fun j => x ⟨3 * j + w, by have := j.isLt; omega⟩)
        (ofFn k fun j => v ⟨3 * j + w, by have := j.isLt; omega⟩) := by
  have left : ∀ (i : Fin (3 * 2 ^ (k + 1))) (i' : Fin (3 * 2 ^ k)), i.val = i'.val →
      Context.mulDivJetInputs x v i = x i' := fun i i' h => by
    rw [Context.mulDivJetInputs, show i.cast _ = Fin.castAdd (3 * 2 ^ k) i' from
      Fin.ext (by simp only [Fin.val_cast, Fin.val_castAdd, h])]
    exact Fin.append_left x v i'
  have right : ∀ (i : Fin (3 * 2 ^ (k + 1))) (i' : Fin (3 * 2 ^ k)), i.val = 3 * 2 ^ k + i'.val →
      Context.mulDivJetInputs x v i = v i' := fun i i' h => by
    rw [Context.mulDivJetInputs, show i.cast _ = Fin.natAdd (3 * 2 ^ k) i' from
      Fin.ext (by simp only [Fin.val_cast, Fin.val_natAdd, h])]
    exact Fin.append_right x v i'
  have hl : ∀ j : Fin (2 ^ k), Context.mulDivJetInputs x v
      ⟨3 * j + w, by have := j.isLt; rw [Nat.pow_succ]; omega⟩ =
        x ⟨3 * j + w, by have := j.isLt; omega⟩ :=
    fun j => left _ _ rfl
  have hh : ∀ j : Fin (2 ^ k), Context.mulDivJetInputs x v
      ⟨3 * (2 ^ k + j) + w, by have := j.isLt; rw [Nat.pow_succ]; omega⟩ =
        v ⟨3 * j + w, by have := j.isLt; omega⟩ :=
    fun j => right _ _ (by dsimp only; ring)
  exact congrArg₂ Coefficients.dual (congrArg (ofFn k) (funext hl)) (congrArg (ofFn k) (funext hh))

/-- Where the constant coefficient `x 2` of `c` is nonzero, `mulDivTop k` is differentiable at `x`
and its derivative along `v` is `mulDivTop (k + 1)` at `x` followed by `v`. -/
private theorem hasFDerivAt_mulDivTop (k : Nat) (x : Fin (3 * 2 ^ k) → ℝ)
    (hx : x ⟨2, by have := Nat.one_le_two_pow (n := k); omega⟩ ≠ 0) :
    ∃ L : (Fin (3 * 2 ^ k) → ℝ) →L[ℝ] ℝ,
      (∀ v, mulDivTop (k + 1) (Context.mulDivJetInputs x v) = L v) ∧
        HasFDerivAt (mulDivTop k) L x := by
  have hA := treeDeriv_ofFn (x := x) k fun j => ⟨3 * j + 0, by have := j.isLt; omega⟩
  have hB := treeDeriv_ofFn (x := x) k fun j => ⟨3 * j + 1, by have := j.isLt; omega⟩
  have hC := treeDeriv_ofFn (x := x) k fun j => ⟨3 * j + 2, by have := j.isLt; omega⟩
  have hc : primal (ofFn k fun j => x ⟨3 * j + 2, by have := j.isLt; omega⟩) ≠ 0 := by
    rw [primal_ofFn]; exact hx
  obtain ⟨L, hL, h⟩ := treeDeriv_top (treeDeriv_div (treeDeriv_mul hA hB) hC hc)
  refine ⟨L, fun v => ?_, h⟩
  rw [← hL v]
  simp only [mulDivTop]
  rw [ofFn_mulDivJetInputs x v 0 (by decide), ofFn_mulDivJetInputs x v 1 (by decide),
    ofFn_mulDivJetInputs x v 2 (by decide)]
  simp only [mul, div, top]

/-- Over the reals `Context.mulDivJet k` is `mulDivTop k` at every order but `2`. -/
private theorem mulDivJet_real_of_ne {k : Nat} (hk : k ≠ 2) (x : Fin (3 * 2 ^ k) → ℝ) :
    Context.mulDivJet k x = mulDivTop k x := by
  rw [Context.mulDivJet, dite_eq_right hk]
  rfl

/-- Over the reals `Context.mulDivJet 2`, which is `Context.mulDivTangentJVP`, is `mulDivTop 2`
where the constant coefficient `x 2` of the divisor is nonzero. -/
private theorem mulDivJet_two_real (x : Fin (3 * 2 ^ 2) → ℝ) (h : x ⟨2, by decide⟩ ≠ 0) :
    Context.mulDivJet 2 x = mulDivTop 2 x := by
  have e : mulDivTop 2 x = top (div (mul
      (.dual (.dual (.scalar (x ⟨0, by decide⟩)) (.scalar (x ⟨3, by decide⟩)))
        (.dual (.scalar (x ⟨6, by decide⟩)) (.scalar (x ⟨9, by decide⟩))))
      (.dual (.dual (.scalar (x ⟨1, by decide⟩)) (.scalar (x ⟨4, by decide⟩)))
        (.dual (.scalar (x ⟨7, by decide⟩)) (.scalar (x ⟨10, by decide⟩)))))
      (.dual (.dual (.scalar (x ⟨2, by decide⟩)) (.scalar (x ⟨5, by decide⟩)))
        (.dual (.scalar (x ⟨8, by decide⟩)) (.scalar (x ⟨11, by decide⟩))))) := rfl
  rw [Context.mulDivJet, dite_eq_left rfl, e]
  change Context.mulDivTangentJVP (x ⟨0, by decide⟩) (x ⟨1, by decide⟩) (x ⟨2, by decide⟩)
    (x ⟨3, by decide⟩) (x ⟨4, by decide⟩) (x ⟨5, by decide⟩) (x ⟨6, by decide⟩)
    (x ⟨7, by decide⟩) (x ⟨8, by decide⟩) (x ⟨9, by decide⟩) (x ⟨10, by decide⟩)
    (x ⟨11, by decide⟩) = _
  rw [Context.mulDivTangentJVP_real]
  simp only [mul, div, add, sub, top]
  field_simp
  ring

/-- Where the constant coefficient `x 2` of the divisor is nonzero, the real `Context.mulDivJet k`
at an order `k ≥ 2` is differentiable at `x` and its derivative along `v` is
`Context.mulDivJet (k + 1)` at `x` followed by `v`. -/
private theorem hasFDerivAt_mulDivJet {k : Nat} (hk : 2 ≤ k) (x : Fin (3 * 2 ^ k) → ℝ)
    (hx : x ⟨2, by have := Nat.one_le_two_pow (n := k); omega⟩ ≠ 0) :
    ∃ L : (Fin (3 * 2 ^ k) → ℝ) →L[ℝ] ℝ,
      (∀ v, Context.mulDivJet (k + 1) (Context.mulDivJetInputs x v) = L v) ∧
        HasFDerivAt (Context.mulDivJet k) L x := by
  obtain ⟨L, hL, h⟩ := hasFDerivAt_mulDivTop k x hx
  refine ⟨L, fun v => by rw [mulDivJet_real_of_ne (by omega), hL], ?_⟩
  by_cases hk2 : k = 2
  · subst hk2
    refine h.congr_of_eventuallyEq ?_
    filter_upwards [(isOpen_ne_fun (continuous_apply _) continuous_const).mem_nhds hx] with y hy
    exact mulDivJet_two_real y hy
  · exact h.congr_of_eventuallyEq (Eventually.of_forall fun y => mulDivJet_real_of_ne hk2 y)

end Numeric.CoefficientTree

namespace Op

variable {s : Shape}

/-- The real forward of `Op.lerp` is differentiable in its three inputs at every input, and its
stored backward is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.lerp derivative 0 1 2]
theorem lerp_backward_eq_adjoint (a b w δ : Tensor ℝ s) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.lerp (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, ())).1)
      (WithLp.toLp 2 (a, WithLp.toLp 2 (b, w))) ∧
    WithLp.toLp 2
        ((((Op.lerp (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, w, ()) (δ, ())).1,
        WithLp.toLp 2
          ((((Op.lerp (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, w, ()) (δ, ())).2.1,
          (((Op.lerp (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, w, ()) (δ, ())).2.2.1)) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.lerp (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, ())).1)
        (WithLp.toLp 2 (a, WithLp.toLp 2 (b, w)))).adjoint δ := by
  op_deriv [Tensor.lerpBackward]

/-- The real forward of `Op.addcmul` is differentiable in its three tensor inputs at every input
and every frozen `value`, and its stored backward is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.addcmul derivative 0 1 2]
theorem addcmul_backward_eq_adjoint (x a b : Tensor ℝ s) (value : Tensor ℝ []) (δ : Tensor ℝ s) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.addcmul (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, value, ())).1)
      (WithLp.toLp 2 (x, WithLp.toLp 2 (a, b))) ∧
    WithLp.toLp 2
        ((((Op.addcmul (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
          (δ, ())).1,
        WithLp.toLp 2
          ((((Op.addcmul (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
            (δ, ())).2.1,
          (((Op.addcmul (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
            (δ, ())).2.2.1)) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.addcmul (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, value, ())).1)
        (WithLp.toLp 2 (x, WithLp.toLp 2 (a, b)))).adjoint δ := by
  op_deriv [Tensor.addcmulBackward]

/-- The real forward of `Op.fma` is differentiable in its three inputs at every input, and its
stored backward is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.fma derivative 0 1 2]
theorem fma_backward_eq_adjoint (x y z δ : Tensor ℝ s) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.fma (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, ())).1)
      (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z))) ∧
    WithLp.toLp 2
        ((((Op.fma (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, z, ()) (δ, ())).1,
        WithLp.toLp 2
          ((((Op.fma (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, z, ()) (δ, ())).2.1,
          (((Op.fma (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, z, ()) (δ, ())).2.2.1)) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.fma (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, ())).1)
        (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z)))).adjoint δ := by
  have e : (Op.fma (s := s)).rule? (α := ℝ) = _ := Op.rule?_fma (α := ℝ) (s := s)
  op_deriv [e]

/-- Where every entry of the divisor `z` is nonzero, the real forward of `Op.mulDiv` is
differentiable in its three inputs and its stored backward is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.mulDiv derivative 0 1 2]
theorem mulDiv_backward_eq_adjoint (x y z δ : Tensor ℝ s) (h : ∀ c, z c ≠ 0) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.mulDiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, ())).1)
      (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z))) ∧
    WithLp.toLp 2
        ((((Op.mulDiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, z, ()) (δ, ())).1,
        WithLp.toLp 2
          ((((Op.mulDiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, z, ()) (δ, ())).2.1,
          (((Op.mulDiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, z, ())
            (δ, ())).2.2.1)) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.mulDiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, ())).1)
        (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z)))).adjoint δ := by
  op_deriv [Tensor.neg, Tensor.mulDivSquare_apply]

/-- Where every entry of the divisor `c` is nonzero, the real forward of `Op.mulDivTangent` is
differentiable in its six inputs and its stored backward is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.mulDivTangent derivative 0 1 2 3 4 5]
theorem mulDivTangent_backward_eq_adjoint (a b c da db dc δ : Tensor ℝ s) (h : ∀ i, c i ≠ 0) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s ×
          WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s))))) =>
        (((Op.mulDivTangent (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd.fst, p.snd.snd.snd.fst, p.snd.snd.snd.snd.fst,
            p.snd.snd.snd.snd.snd, ())).1)
      (WithLp.toLp 2 (a, WithLp.toLp 2 (b, WithLp.toLp 2 (c, WithLp.toLp 2 (da,
        WithLp.toLp 2 (db, dc)))))) ∧
    WithLp.toLp 2
        ((((Op.mulDivTangent (s := s)).rule? (α := ℝ) |>.get rfl).backward
          (a, b, c, da, db, dc, ()) (δ, ())).1,
        WithLp.toLp 2
          ((((Op.mulDivTangent (s := s)).rule? (α := ℝ) |>.get rfl).backward
            (a, b, c, da, db, dc, ()) (δ, ())).2.1,
          WithLp.toLp 2
            ((((Op.mulDivTangent (s := s)).rule? (α := ℝ) |>.get rfl).backward
              (a, b, c, da, db, dc, ()) (δ, ())).2.2.1,
            WithLp.toLp 2
              ((((Op.mulDivTangent (s := s)).rule? (α := ℝ) |>.get rfl).backward
                (a, b, c, da, db, dc, ()) (δ, ())).2.2.2.1,
              WithLp.toLp 2
                ((((Op.mulDivTangent (s := s)).rule? (α := ℝ) |>.get rfl).backward
                  (a, b, c, da, db, dc, ()) (δ, ())).2.2.2.2.1,
                (((Op.mulDivTangent (s := s)).rule? (α := ℝ) |>.get rfl).backward
                  (a, b, c, da, db, dc, ()) (δ, ())).2.2.2.2.2.1))))) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s ×
          WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s))))) =>
        (((Op.mulDivTangent (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd.fst, p.snd.snd.snd.fst, p.snd.snd.snd.snd.fst,
            p.snd.snd.snd.snd.snd, ())).1)
        (WithLp.toLp 2 (a, WithLp.toLp 2 (b, WithLp.toLp 2 (c, WithLp.toLp 2 (da,
          WithLp.toLp 2 (db, dc))))))).adjoint δ := by
  op_deriv [Tensor.neg, Tensor.mulDivSquare_apply]

/-- Entry `c` of the inputs `Context.mulDivJetInputs x dx` of tensors is
`Context.mulDivJetInputs` of the entries `c`. -/
private theorem mulDivJetInputs_apply {k : Nat} (x dx : Fin (3 * 2 ^ k) → Tensor ℝ s)
    (c : s.Coord) :
    (fun j => Context.mulDivJetInputs x dx j c) =
      Context.mulDivJetInputs (fun j => x j c) (fun j => dx j c) := by
  have h : ∀ i, Fin.append x dx i c = Fin.append (fun j => x j c) (fun j => dx j c) i := by
    intro i
    induction i using Fin.addCases with
    | left i => simp only [Fin.append_left]
    | right i => simp only [Fin.append_right]
  funext j
  exact h _

/-- Where entry `c` of input `2`, the divisor's value, is nonzero at every `c`, the real forward of
`Op.mulDivJet k` is differentiable in its `3 * 2 ^ k` inputs together and its stored backward is the
adjoint of the derivative. -/
@[op_cert TorchLean.Op.mulDivJet derivative]
theorem mulDivJet_backward_eq_adjoint (k : Nat) (hk : 2 ≤ k)
    (xs : Port.Values ℝ (List.replicate (3 * 2 ^ k) (.value s))) (δ : Tensor ℝ s)
    (h : ∀ c, List.TProd.replicateParts (β := Port.Carrier ℝ) _ _ xs
      ⟨2, by have := Nat.one_le_two_pow (n := k); omega⟩ c ≠ 0) :
    DifferentiableAt ℝ (fun p : PiLp 2 (fun _ : Fin (3 * 2 ^ k) => Tensor ℝ s) =>
        (((Op.mulDivJet (s := s) k hk).rule? (α := ℝ) |>.get rfl).forward
          (List.TProd.ofReplicateParts _ _ p.ofLp)).1)
      (WithLp.toLp 2 (List.TProd.replicateParts (β := Port.Carrier ℝ) _ _ xs)) ∧
    WithLp.toLp 2 (List.TProd.replicateParts (β := Port.Tangent ℝ) _ _
        (((Op.mulDivJet (s := s) k hk).rule? (α := ℝ) |>.get rfl).backward xs (δ, ()))) =
      (fderiv ℝ (fun p : PiLp 2 (fun _ : Fin (3 * 2 ^ k) => Tensor ℝ s) =>
        (((Op.mulDivJet (s := s) k hk).rule? (α := ℝ) |>.get rfl).forward
          (List.TProd.ofReplicateParts _ _ p.ofLp)).1)
        (WithLp.toLp 2 (List.TProd.replicateParts (β := Port.Carrier ℝ) _ _ xs))).adjoint δ := by
  choose L hL hD using fun c =>
    Numeric.CoefficientTree.hasFDerivAt_mulDivJet hk
      (fun j => List.TProd.replicateParts (β := Port.Carrier ℝ) _ _ xs j c) (h c)
  have hp := pointwisePi_backward_eq_adjoint
    (fun p : PiLp 2 (fun _ : Fin (3 * 2 ^ k) => Tensor ℝ s) =>
      (((Op.mulDivJet (s := s) k hk).rule? (α := ℝ) |>.get rfl).forward
        (List.TProd.ofReplicateParts _ _ p.ofLp)).1)
    (fun _ => Context.mulDivJet k) (fun i c => L c fun j => if i = j then 1 else 0)
    (List.TProd.replicateParts (β := Port.Carrier ℝ) _ _ xs) δ
    (List.TProd.replicateParts (β := Port.Tangent ℝ) _ _
      (((Op.mulDivJet (s := s) k hk).rule? (α := ℝ) |>.get rfl).backward xs (δ, ())))
    (fun p c => by
      show Tensor.mulDivJet k (List.TProd.replicateParts (β := Port.Carrier ℝ) (Port.value s) _
        (List.TProd.ofReplicateParts (β := Port.Carrier ℝ) (Port.value s) _ p.ofLp)) c = _
      rw [List.TProd.replicateParts_ofReplicateParts, Tensor.mulDivJet_apply])
    (fun c => (hD c).congr_fderiv (ContinuousLinearMap.ext fun v => by
      rw [show L c v = (L c).toLinearMap v from rfl, LinearMap.pi_apply_eq_sum_univ]
      simp only [ContinuousLinearMap.coe_coe, FunLike.coe_sum, Finset.sum_apply,
        FunLike.coe_smul, Pi.smul_apply, ContinuousLinearMap.proj_apply,
        smul_eq_mul]
      exact Finset.sum_congr rfl fun i _ => mul_comm _ _))
    (fun i c => by
      show List.TProd.replicateParts (β := Port.Tangent ℝ) (Port.value s) _
        (List.TProd.ofReplicateParts (β := Port.Tangent ℝ) (Port.value s) _ fun i =>
          Tensor.mulDivJet (k + 1)
            (Context.mulDivJetInputs (List.TProd.replicateParts (β := Port.Carrier ℝ) _ _ xs)
              fun j => if j = i then δ else 0)) i c = _
      rw [List.TProd.replicateParts_ofReplicateParts, Tensor.mulDivJet_apply,
        mulDivJetInputs_apply]
      have e : (fun j => (if j = i then δ else 0 : Tensor ℝ s) c) =
          δ c • fun j => if i = j then (1 : ℝ) else 0 := funext fun j => by
        by_cases hj : j = i
        · simp [hj]
        · simp [hj, Ne.symm hj]
      rw [e, hL, map_smul, smul_eq_mul, mul_comm])
  exact ⟨hp.1.differentiableAt, hp.2⟩

/-- Where `value` is zero or every entry of the divisor `b` is nonzero, the real forward of
`Op.addcdiv` is differentiable in its three tensor inputs and its stored backward is the adjoint
of the derivative. This is the exact set: for a nonzero `value` the entry `x + value (a / b)` is
not continuous in `(a, b)` where the divisor entry is zero. -/
@[op_cert TorchLean.Op.addcdiv derivative 0 1 2]
theorem addcdiv_backward_eq_adjoint (x a b : Tensor ℝ s) (value : Tensor ℝ []) (δ : Tensor ℝ s)
    (h : value.item = 0 ∨ ∀ c, b c ≠ 0) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, value, ())).1)
      (WithLp.toLp 2 (x, WithLp.toLp 2 (a, b))) ∧
    WithLp.toLp 2
        ((((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
          (δ, ())).1,
        WithLp.toLp 2
          ((((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
            (δ, ())).2.1,
          (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
            (δ, ())).2.2.1)) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, value, ())).1)
        (WithLp.toLp 2 (x, WithLp.toLp 2 (a, b)))).adjoint δ := by
  rcases h with h | h
  · op_deriv [Tensor.addcdivBackward, h, zero_smul]
  · op_deriv [Tensor.addcdivBackward]

/-- The real forward of `Op.addcdiv` is differentiable in its first input alone at every input,
and its stored pullback to that input is the adjoint of the derivative. At a zero divisor entry
the real forward rests on Lean's `a / 0 = 0`, where the float operator returns an infinity or a
NaN. -/
@[op_cert TorchLean.Op.addcdiv derivative 0]
theorem addcdiv_input_backward_eq_adjoint (x a b : Tensor ℝ s) (value : Tensor ℝ [])
    (δ : Tensor ℝ s) :
    DifferentiableAt ℝ (fun y => (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (y, a, b, value, ())).1) x ∧
    (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
        (δ, ())).1 =
      (fderiv ℝ (fun y => (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (y, a, b, value, ())).1) x).adjoint δ := by
  op_deriv [Tensor.addcdivBackward]

/-- The real forward of `Op.addcdiv` is differentiable in its second input alone at every input,
and its stored pullback to that input is the adjoint of the derivative. At a zero divisor entry
the real forward and pullback rest on Lean's `a / 0 = 0`, where the float operator returns an
infinity or a NaN. -/
@[op_cert TorchLean.Op.addcdiv derivative 1]
theorem addcdiv_numerator_backward_eq_adjoint (x a b : Tensor ℝ s) (value : Tensor ℝ [])
    (δ : Tensor ℝ s) :
    DifferentiableAt ℝ (fun y => (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (x, y, b, value, ())).1) a ∧
    (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
        (δ, ())).2.1 =
      (fderiv ℝ (fun y => (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (x, y, b, value, ())).1) a).adjoint δ := by
  op_deriv [Tensor.addcdivBackward, Tensor.div_eq_mul_map_inv]

/-- Where `value` is zero or each coordinate has a nonzero divisor entry or a zero numerator entry,
the real forward of `Op.addcdiv` is differentiable in its divisor alone, and its stored pullback to
the divisor is the adjoint of the derivative. This is the exact set: for a nonzero `value`, at a
coordinate with a zero divisor entry and a nonzero numerator entry, `x + value (a / t)` is not
continuous in `t`. -/
@[op_cert TorchLean.Op.addcdiv derivative 2]
theorem addcdiv_divisor_backward_eq_adjoint (x a b : Tensor ℝ s) (value : Tensor ℝ [])
    (δ : Tensor ℝ s) (h : value.item = 0 ∨ ∀ c, b c ≠ 0 ∨ a c = 0) :
    DifferentiableAt ℝ (fun y => (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (x, a, y, value, ())).1) b ∧
    (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
        (δ, ())).2.2.1 =
      (fderiv ℝ (fun y => (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (x, a, y, value, ())).1) b).adjoint δ := by
  simp only [Op.rule?_addcdiv, Option.get_some, Tensor.addcdivBackward]
  have hd : ∀ c, HasDerivAt (fun t => x c + value.item * (a c / t))
      (-(value.item * (a c / b c / b c))) (b c) := fun c => by
    by_cases hv : value.item = 0
    · simp only [hv, zero_mul, add_zero, neg_zero]
      exact hasDerivAt_const _ _
    rcases h.resolve_left hv c with hb | ha
    · exact (((hasDerivAt_const (b c) (a c)).div (hasDerivAt_id' (b c)) hb).const_mul
        value.item |>.const_add (x c)).congr_deriv (by ring)
    · simp only [ha, zero_div, mul_zero, add_zero, neg_zero]
      exact hasDerivAt_const _ _
  have hF : ∀ y c, Tensor.addcdiv x a y value.item c = x c + value.item * (a c / y c) :=
    fun y c => by simp only [Tensor.addcdiv_apply, Context.addcdiv]
  refine (HasPullbackAt.pointwise _ _ hF hd (hasPullbackAt_id b)).derivCert
    (Tensor.ext fun c => ?_)
  simp only [Tensor.zipWith3_apply, slopeCLM_apply, Context.mulDivSquare_real]
  ring

/-- At every real input, entry `c` of the stored pullbacks of `Op.addcdiv` is `δ c`,
`δ c * value / b c` and `-(δ c * value * (a c / b c / b c))`. At a zero divisor entry, where the
forward is not continuous in the divisor for a nonzero `value` and numerator entry, they are
`δ c`, `0` and `0` by Lean's `a / 0 = 0`, and the float operator returns an infinity or a NaN
there. -/
@[op_cert TorchLean.Op.addcdiv convention]
theorem addcdiv_backward_eq (x a b : Tensor ℝ s) (value : Tensor ℝ []) (δ : Tensor ℝ s)
    (c : s.Coord) :
    (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
        (δ, ())).1 c = δ c ∧
      (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
        (δ, ())).2.1 c = δ c * value.item / b c ∧
      (((Op.addcdiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, a, b, value, ())
        (δ, ())).2.2.1 c = -(δ c * value.item * (a c / b c / b c)) := by
  simp only [Op.rule?_addcdiv, Option.get_some, Tensor.addcdivBackward, Tensor.zipWith_apply,
    Tensor.zipWith3_apply, Context.mulDiv_real, Context.mulDivSquare_real, mul_div_assoc, true_and]
  ring

/-- Where no coordinate has both entries zero, the real forward of `Op.hypot` is differentiable in
both inputs and its stored backward is the adjoint of the derivative. This is the exact set: at a
coordinate where both entries are zero, `√(a² + b²)` has no derivative in either entry. -/
@[op_cert TorchLean.Op.hypot derivative 0 1]
theorem hypot_backward_eq_adjoint (a b δ : Tensor ℝ s) (h : ∀ c, a c ≠ 0 ∨ b c ≠ 0) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.hypot (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (a, b)) ∧
    WithLp.toLp 2
        ((((Op.hypot (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).1,
        (((Op.hypot (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.hypot (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (a, b))).adjoint δ := by
  have h' : ∀ c, (a * a + b * b) c ≠ 0 := fun c => by
    simp only [Tensor.add_apply, Tensor.mul_apply]
    rcases h c with h | h
    · exact (add_pos_of_pos_of_nonneg (mul_self_pos.mpr h) (mul_self_nonneg _)).ne'
    · exact (add_pos_of_nonneg_of_pos (mul_self_nonneg _) (mul_self_pos.mpr h)).ne'
  op_deriv

/-- At every input, the stored pullbacks of `Op.hypot` are `δ a / hypot a b` and
`δ b / hypot a b`. At a coordinate where both entries are zero, where `hypot` has no derivative,
both are zero. -/
@[op_cert TorchLean.Op.hypot convention]
theorem hypot_backward_eq (a b δ : Tensor ℝ s) :
    (((Op.hypot (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).1 =
        δ * a / Tensor.hypot a b ∧
      (((Op.hypot (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).2.1 =
        δ * b / Tensor.hypot a b := by
  constructor <;> simp only [Op.rule?_hypot, Option.get_some, Tensor.hypotBackward_real]

/-- Over the reals, the rule of `Op.cbrt` is its table arm at `TorchLean.cbrt`. -/
@[op_deriv_simps] theorem rule?_cbrt_real :
    (Op.cbrt (s := s)).rule? (α := ℝ) = some
      { forward := fun xs => (Tensor.map TorchLean.cbrt xs.1, ())
        backward := fun xs g => (Tensor.zipWith (fun x seed => seed * (((1 / 3 : Rat) : ℝ) *
          (1 / (TorchLean.cbrt x * TorchLean.cbrt x)))) xs.1 g.1, ())
        jvp? := some fun xs dxs => (Tensor.zipWith (fun x dx => dx * (((1 / 3 : Rat) : ℝ) *
          (1 / (TorchLean.cbrt x * TorchLean.cbrt x)))) xs.1 dxs.1, ()) } :=
  Op.rule?_cbrt (α := ℝ) (s := s)

/-- Where no entry is zero, the real forward of `Op.cbrt` is differentiable and its stored
backward `δ / (3 ∛x²)` is the adjoint of the derivative. This is the exact set: the cube root has
no derivative at zero (`not_differentiableAt_cbrt_zero`). -/
@[op_cert TorchLean.Op.cbrt derivative]
theorem cbrt_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) :
    DifferentiableAt ℝ (fun y => (((Op.cbrt (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (y, ())).1) x ∧
      (((Op.cbrt (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.cbrt (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ := by
  have hd : ∀ c, HasDerivAt TorchLean.cbrt
      (1 / 3 * (1 / (TorchLean.cbrt (x c) * TorchLean.cbrt (x c)))) (x c) :=
    fun c => hasDerivAt_cbrt (hx c)
  op_deriv

/-- At every real input, entry `c` of the stored backward of `Op.cbrt` is `δ c / (3 ∛(x c)²)`. It
is zero where `x c` is zero, where the cube root has no derivative, and in a binary format an
infinity or a NaN there. -/
@[op_cert TorchLean.Op.cbrt convention]
theorem cbrt_backward_eq (x δ : Tensor ℝ s) :
    (((Op.cbrt (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
      Tensor.zipWith (fun t d => d / (3 * (TorchLean.cbrt t * TorchLean.cbrt t))) x δ := by
  simp only [rule?_cbrt_real, Option.get_some]
  congr 1
  funext t d
  push_cast
  ring

/-- At either formula, the real forward of `Op.gelu` is differentiable at every input and its
stored backward is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.gelu derivative]
theorem gelu_approximate_backward_eq_adjoint (approximate : GELUApproximation)
    (x δ : Tensor ℝ s) :
    DifferentiableAt ℝ (fun y => (((Op.gelu (s := s) approximate).rule? (α := ℝ) |>.get
        (by cases approximate <;> rfl)).forward (y, ())).1) x ∧
      (((Op.gelu (s := s) approximate).rule? (α := ℝ) |>.get
          (by cases approximate <;> rfl)).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.gelu (s := s) approximate).rule? (α := ℝ) |>.get
          (by cases approximate <;> rfl)).forward (y, ())).1) x).adjoint δ := by
  cases approximate
  · exact (gelu_none_backward_eq_adjoint x δ).imp_left HasFDerivAt.differentiableAt
  · exact (gelu_tanh_backward_eq_adjoint x δ).imp_left HasFDerivAt.differentiableAt

/-- At every real input and either policy, entry `c` of the stored backward of `Op.sqrt` is
`δ c / (2 √(x c))`. It is zero where `x c` is zero, where the root has no derivative, and where
`x c` is negative, and in a binary format the raw policy gives an infinity at a zero entry and a
NaN at a negative one. -/
@[op_cert TorchLean.Op.sqrt convention]
theorem sqrt_backward_eq (policy : Tensor.SqrtPolicy) (x δ : Tensor ℝ s) :
    (((Op.sqrt (s := s) policy).rule? (α := ℝ) |>.get (by cases policy <;> rfl)).backward
        (x, ()) (δ, ())).1 =
      Tensor.zipWith (fun t d => d / (2 * √t)) x δ := by
  refine Tensor.ext fun c => ?_
  cases policy
  · show (Tensor.zipWith _ x δ) c = _
    rw [Tensor.zipWith_apply, Tensor.zipWith_apply]
    show δ c / (((2 : ℕ) : ℝ) * |√(x c)|) = _
    rw [abs_of_nonneg (Real.sqrt_nonneg _), Nat.cast_ofNat]
  · show (Tensor.zipWith _ x δ) c = _
    rw [Tensor.zipWith_apply, Tensor.zipWith_apply]
    show (if x c > 0 then _ else _) = _
    split_ifs with h
    · show δ c / (((2 : ℕ) : ℝ) * √(x c)) = _
      rw [Nat.cast_ofNat]
    · rw [Real.sqrt_eq_zero_of_nonpos (not_lt.mp h), mul_zero, div_zero, zero_mul]

/-- At every real input, entry `c` of the stored backward of `Op.rsqrt` is
`-(1 / 2) δ c (√(x c))⁻¹ ^ 3`. It is zero where `x c` is zero, where the forward has no
derivative, and where `x c` is negative, and in a binary format an infinity at a zero entry and a
NaN at a negative one. -/
@[op_cert TorchLean.Op.rsqrt convention]
theorem rsqrt_backward_eq (x δ : Tensor ℝ s) :
    (((Op.rsqrt (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
      Tensor.zipWith (fun t d => -(1 / 2) * d * (√t)⁻¹ ^ 3) x δ := by
  refine Tensor.ext fun c => ?_
  show (Tensor.rsqrtBackward x δ) c = _
  rw [Tensor.rsqrtBackward_real, Tensor.zipWith_apply]
  ring

end Op

end TorchLean
