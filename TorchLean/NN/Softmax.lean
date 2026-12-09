/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

import TorchLean.Tensor.Elementwise.Real
public import TorchLean.Tensor.LinearAlgebra.Matrix
public import TorchLean.Tensor.Numeric.Real
public import TorchLean.NN.Gradients.Activation
public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.Layers.Attention
public import TorchLean.Tensor.Context.Real

/-!
# Softmax analysis properties

Real-valued facts about the spec softmax operators. The vector kernels live in
`TorchLean.Tensor.Layers.Activation` and the axis-parametric operators in
`TorchLean.Tensor.Layers.Softmax`. The proofs need real analysis and finite sums, which is why
the module sits under `TorchLean/NN/`.

Theorems:

- `Softmax.pivot?_eq_none` and `Softmax.pivot?_spec`: the pivot scan finds no key exactly when the
  mask blocks every key, and otherwise an allowed key whose value bounds every allowed value.
- `sum_shiftedExp_bounds`: the shifted exponentials sum to between `1` and the axis length.
- `Softmax.getScalar_vec`: with or without a mask, coordinate `i` is `exp(xᵢ)` over the sum of
  the allowed exponentials on an allowed key and `0` otherwise; `getScalar_vec_eq_exp_div` is the
  unmasked case.
- `vec_pos`, `vec_mem_unitInterval`, `Softmax.sum_vec` and `sum_vec_mask`: every coordinate lies
  in `[0,1]` and is positive without a mask, and a row with an allowed key sums to `1`.
- `sum_softmaxBackward`: the stable softmax VJP has coordinate sum zero.
- `abs_softmaxBackward_le`: upstream coordinates bounded by `G` give VJP
  coordinates bounded by `2G`, whatever the axis length.
- `sum_softmax_row`: every row of an axis-`1` matrix softmax sums to `1` when there is at least
  one key.
- `Softmax.getScalar_vec_eq_exp_div` and `LogSoftmax.getScalar_vec_eq_sub_log`: over `ℝ`
  the stable kernels agree coordinatewise with the textbook formulas. The analytic `Vec.softmax`
  and `Vec.logSoftmax` of `TorchLean.NN.Softmax.FDeriv` and `TorchLean.NN.Softmax.Log` are these
  kernels in Euclidean coordinates, and these theorems give their closed forms.
- `softmax_zero_vec`, `softmax_one_matrix` and `unstack_softmax_one`: on vectors and matrix rows the
  axis-parametric operators reduce to the vector kernels.

The pivot lemmas hold on every carrier whose comparison is read through a real value. The rest is
stated over `ℝ` because positivity of `exp` and division by a positive denominator are what let
the outputs be read as probabilities. Overflow and underflow in a float
implementation are outside these theorems: rounded subtraction, exponential evaluation and
denominator accumulation need separate bounds.
-/

@[expose] public section

open scoped BigOperators
open FloatLib.Numerics (MathFunctions)

noncomputable section

namespace TorchLean

open TorchLean.Tensor

/-! ## The pivot shift -/

/-- Without a mask every key is allowed. -/
@[simp] theorem Softmax.allowed_none {n : Nat} (j : Fin n) : allowed none j = true := rfl

/-- A Boolean mask allows exactly its true keys. -/
@[simp] theorem Softmax.allowed_some {n : Nat} (mask : Tensor Bool [n]) (j : Fin n) :
    allowed (some mask) j = mask.getScalar j := rfl

/-- The pivot scan finds no key exactly when the mask blocks every key, on every carrier. -/
theorem Softmax.pivot?_eq_none {α : Type} [Storage α] [Context α] {n : Nat}
    (t : Tensor α [n]) (mask : Option (Tensor Bool [n])) :
    pivot? t mask = none ↔ ∀ j, allowed mask j = false := by
  have scan : ∀ (keys : List (Fin n)) (initial : Option (Fin n)),
      keys.foldl (fun best i =>
        if allowed mask i then
          match best with
          | none => some i
          | some current => some (if t.getScalar i > t.getScalar current then i else current)
        else best) initial = none ↔
        initial = none ∧ ∀ j ∈ keys, allowed mask j = false := by
    intro keys
    induction keys with
    | nil => simp
    | cons i keys ih =>
        intro initial
        rw [List.foldl_cons, ih]
        cases initial <;> cases h : allowed mask i <;> simp [h]
  exact (scan (List.finRange n) none).trans (by simp)

/-- On a carrier whose comparison `>` is read through `f : α → ℝ`, the pivot scan returns an
allowed key whose reading bounds the reading of every allowed key.

`f` is the identity on `ℝ` and the real value on rounded reals. IEEE floats are not such a
carrier, since a NaN compares false with everything. -/
theorem Softmax.pivot?_spec {α : Type} [Storage α] [Context α] (f : α → ℝ)
    (hgt : ∀ x y : α, x > y ↔ f y < f x) {n : Nat} (t : Tensor α [n])
    (mask : Option (Tensor Bool [n])) {p : Fin n} (hp : pivot? t mask = some p) :
    allowed mask p = true ∧ ∀ j, allowed mask j = true → f (t.getScalar j) ≤ f (t.getScalar p) := by
  let step : Option (Fin n) → Fin n → Option (Fin n) := fun best i =>
    if allowed mask i then
      match best with
      | none => some i
      | some current => some (if t.getScalar i > t.getScalar current then i else current)
    else best
  -- One step keeps an allowed best key and never lowers its reading.
  have hstep : ∀ best i, (∀ c, best = some c → allowed mask c = true) →
      ∃ b?, step best i = b? ∧ (∀ b, b? = some b → allowed mask b = true) ∧
        (allowed mask i = true → ∃ b, b? = some b ∧ f (t.getScalar i) ≤ f (t.getScalar b)) ∧
        (∀ c, best = some c → ∃ b, b? = some b ∧ f (t.getScalar c) ≤ f (t.getScalar b)) := by
    intro best i hbest
    refine ⟨step best i, rfl, ?_, ?_, ?_⟩
    · intro b hb
      by_cases hi : allowed mask i = true
      · cases best with
        | none =>
            simp only [step, hi, ↓reduceIte, Option.some.injEq] at hb
            exact hb ▸ hi
        | some c =>
            simp only [step, hi, ↓reduceIte, Option.some.injEq] at hb
            split_ifs at hb
            · exact hb ▸ hi
            · exact hb ▸ hbest c rfl
      · simp only [step, hi, Bool.false_eq_true, ↓reduceIte] at hb
        exact hbest b hb
    · intro hi
      cases best with
      | none => exact ⟨i, by simp [step, hi], le_rfl⟩
      | some c =>
          by_cases hlt : t.getScalar i > t.getScalar c
          · exact ⟨i, by simp [step, hi, hlt], le_rfl⟩
          · exact ⟨c, by simp [step, hi, hlt], not_lt.mp (mt (hgt _ _).mpr hlt)⟩
    · intro c hc
      subst hc
      by_cases hi : allowed mask i = true
      · by_cases hlt : t.getScalar i > t.getScalar c
        · exact ⟨i, by simp [step, hi, hlt], ((hgt _ _).mp hlt).le⟩
        · exact ⟨c, by simp [step, hi, hlt], le_rfl⟩
      · exact ⟨c, by simp [step, hi], le_rfl⟩
  have scan : ∀ (keys : List (Fin n)) (initial : Option (Fin n)),
      (∀ c, initial = some c → allowed mask c = true) → ∀ q, keys.foldl step initial = some q →
        allowed mask q = true ∧
          (∀ j ∈ keys, allowed mask j = true → f (t.getScalar j) ≤ f (t.getScalar q)) ∧
          (∀ c, initial = some c → f (t.getScalar c) ≤ f (t.getScalar q)) := by
    intro keys
    induction keys with
    | nil =>
        intro initial hinitial q hq
        simp only [List.foldl_nil] at hq
        exact ⟨hinitial q hq, by simp, fun c hc => by rw [hq] at hc; cases hc; exact le_rfl⟩
    | cons i keys ih =>
        intro initial hinitial q hq
        obtain ⟨b?, hb?, hallowed, hi, hkeep⟩ := hstep initial i hinitial
        rw [List.foldl_cons, hb?] at hq
        obtain ⟨hq, hkeys, hfirst⟩ := ih b? hallowed q hq
        refine ⟨hq, ?_, ?_⟩
        · intro j hj hallowedj
          rcases List.mem_cons.mp hj with rfl | hj
          · obtain ⟨b, hb, hle⟩ := hi hallowedj
            exact hle.trans (hfirst b hb)
          · exact hkeys j hj hallowedj
        · intro c hc
          obtain ⟨b, hb, hle⟩ := hkeep c hc
          exact hle.trans (hfirst b hb)
  obtain ⟨hallowed, hkeys, -⟩ := scan (List.finRange n) none (by simp) p hp
  exact ⟨hallowed, fun j hj => hkeys j (List.mem_finRange j) hj⟩

/-- Unmasked, `Softmax.pivot` bounds every key's reading on a carrier whose `>` is read through
`f`. -/
theorem Softmax.le_pivot {α : Type} [Storage α] [Context α] (f : α → ℝ)
    (hgt : ∀ x y : α, x > y ↔ f y < f x) {n : Nat} (t : Tensor α [n]) (h : 0 < n) (j : Fin n) :
    f (t.getScalar j) ≤ f (t.getScalar (pivot t h)) :=
  (pivot?_spec f hgt t none (pivot?_none t h)).2 j rfl

/-- On a carrier without a quotient replay, `Softmax.normalizeWeights` divides by the sum. -/
theorem Softmax.normalizeWeights_eq_div {α : Type} [Storage α] [Context α] {n : Nat}
    (values : Tensor α [n]) (h : Numeric.QuotientArithmetic.supported (α := α) = false) :
    normalizeWeights values = values / Tensor.full _ (Tensor.sum values) := by
  simp only [normalizeWeights, h, Bool.not_false, ↓reduceIte]

/-- Coordinate formula for the shifted exponentials: `exp (tⱼ - tₚ)` on an allowed key and `0`
on a blocked one. -/
theorem Softmax.getScalar_shiftedExp {n : Nat} (t : Tensor ℝ [n])
    (mask : Option (Tensor Bool [n])) (p j : Fin n) :
    (shiftedExp t mask p).getScalar j =
      if allowed mask j then Real.exp (t.getScalar j - t.getScalar p) else 0 := by
  simp [shiftedExp, MathFunctions.exp_real]

/-- Over `ℝ`, when the pivot scan returns `p`, the shifted exponentials lie in `[0, 1]`, the one at
`p` is `1`, and their sum lies in `[1, n]`, so the stable denominator never vanishes. -/
theorem Softmax.sum_shiftedExp_bounds {n : Nat} (t : Tensor ℝ [n])
    (mask : Option (Tensor Bool [n])) {p : Fin n} (hp : pivot? t mask = some p) :
    1 ≤ Tensor.sum (shiftedExp t mask p) ∧ Tensor.sum (shiftedExp t mask p) ≤ n := by
  obtain ⟨hpAllowed, hmax⟩ := pivot?_spec id (fun _ _ => Iff.rfl) t mask hp
  have hnonneg (j : Fin n) : 0 ≤ (shiftedExp t mask p).getScalar j := by
    rw [getScalar_shiftedExp]
    split_ifs
    · exact (Real.exp_pos _).le
    · exact le_rfl
  have hle (j : Fin n) : (shiftedExp t mask p).getScalar j ≤ 1 := by
    rw [getScalar_shiftedExp]
    split_ifs with hj
    · exact Real.exp_le_one_iff.mpr (sub_nonpos.mpr (hmax j hj))
    · exact zero_le_one
  have hpivot : (shiftedExp t mask p).getScalar p = 1 := by
    simp [getScalar_shiftedExp, hpAllowed]
  rw [Tensor.sum_vector]
  constructor
  · calc
      (1 : ℝ) = (shiftedExp t mask p).getScalar p := hpivot.symm
      _ ≤ ∑ j, (shiftedExp t mask p).getScalar j :=
        Finset.single_le_sum (fun j _ => hnonneg j) (Finset.mem_univ p)
  · calc
      (∑ j, (shiftedExp t mask p).getScalar j) ≤ ∑ _j : Fin n, (1 : ℝ) :=
        Finset.sum_le_sum fun j _ => hle j
      _ = n := by simp

/-! ## Normalized coordinates -/

/-- Over `ℝ`, the stable vector softmax with or without a mask is the quotient of the allowed
exponentials by their sum: `exp (tᵢ) / ∑ⱼ exp (tⱼ)` over the allowed keys, `0` on a blocked key
and on a row that blocks every key.

The pivot shift is a common factor `exp (-tₚ)` of the numerator and the denominator, so the
formula needs no fact about which key the scan picks. The proofs in this file unfold the stable
kernel only through this lemma. -/
theorem Softmax.getScalar_vec {n : Nat} (t : Tensor ℝ [n]) (mask : Option (Tensor Bool [n]))
    (i : Fin n) :
    (vec t mask).getScalar i =
      (if allowed mask i then Real.exp (t.getScalar i) else 0) /
        ∑ j, (if allowed mask j then Real.exp (t.getScalar j) else 0) := by
  unfold vec
  split
  · rename_i h
    have hall := (pivot?_eq_none t mask).mp h
    simp [hall]
  · rename_i p _
    have hterm (j : Fin n) :
        (shiftedExp t mask p).getScalar j =
          (if allowed mask j then Real.exp (t.getScalar j) else 0) *
            Real.exp (-t.getScalar p) := by
      rw [getScalar_shiftedExp]
      split_ifs
      · rw [Real.exp_sub, Real.exp_neg, div_eq_mul_inv]
      · rw [zero_mul]
    rw [normalizeWeights_eq_div _ Numeric.QuotientArithmetic.supported_real, div_def,
      getScalar_zipWith, getScalar_full, Tensor.sum_vector]
    simp_rw [hterm]
    rw [← Finset.sum_mul]
    exact mul_div_mul_right _ _ (Real.exp_ne_zero _)

/-- Over `ℝ`, the unmasked stable softmax agrees coordinatewise with the textbook formula
`exp(xᵢ) / ∑ⱼ exp(xⱼ)`.

Analytic developments work with the unshifted formula through this lemma, while the spec keeps
its overflow-safe implementation. -/
theorem Softmax.getScalar_vec_eq_exp_div {n : Nat} (t : Tensor ℝ [n]) (i : Fin n) :
    Tensor.getScalar (vec (α := ℝ) t) i =
      Real.exp (Tensor.getScalar t i) /
        ∑ j, Real.exp (Tensor.getScalar t j) := by
  simpa using getScalar_vec t none i

/-- Over `ℝ`, the stable log-softmax agrees coordinatewise with `xᵢ - log ∑ⱼ exp(xⱼ)`. -/
theorem LogSoftmax.getScalar_vec_eq_sub_log {n : Nat}
    (t : Tensor ℝ [Nat.succ n]) (i : Fin (Nat.succ n)) :
    Tensor.getScalar (vec (α := ℝ)
        (n := Nat.succ n) t) i =
      Tensor.getScalar t i -
        Real.log (∑ j, Real.exp (Tensor.getScalar t j)) := by
  let pivot : Fin (Nat.succ n) := Softmax.pivot t
  let m := t.getScalar pivot
  let shifted := t - Tensor.full _ m
  let tail : Tensor ℝ [Nat.succ n] := Tensor.ofFn fun j =>
    if j = pivot then 0 else MathFunctions.exp (shifted.getScalar j)
  have hshift (j : Fin (Nat.succ n)) : shifted.getScalar j = t.getScalar j - m := by
    simp [shifted, sub_def]
  have hpartition : 1 + Tensor.sum tail =
      ∑ j, Real.exp (t.getScalar j - m) := by
    rw [Tensor.sum_vector]
    simp only [tail, Tensor.getScalar_ofFn, hshift, MathFunctions.exp]
    calc
      1 + ∑ j, (if j = pivot then 0 else Real.exp (t.getScalar j - m)) =
          ∑ j, ((if j = pivot then 1 else 0) +
            (if j = pivot then 0 else Real.exp (t.getScalar j - m))) := by
        rw [Finset.sum_add_distrib]
        simp
      _ = _ := by
        apply Finset.sum_congr rfl
        intro j _
        by_cases h : j = pivot <;> simp [h, m]
  have hweight : (∑ j, Real.exp (t.getScalar j - m)) =
      (∑ j, Real.exp (t.getScalar j)) * Real.exp (-m) := by
    simp_rw [sub_eq_add_neg, Real.exp_add]
    rw [Finset.sum_mul]
  have hsumPos : 0 < ∑ j, Real.exp (Tensor.getScalar t j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have hlog : Context.log1p (Tensor.sum tail) =
      Real.log (∑ j, Real.exp (Tensor.getScalar t j)) -
        m := by
    rw [Context.log1p_eq_log_one_add, hpartition, hweight,
      Real.log_mul (ne_of_gt hsumPos) (Real.exp_ne_zero _),
      Real.log_exp, sub_eq_add_neg]
  have hfinite : Algebraic.isInf m = false := by simp [Algebraic.isInf]
  change Tensor.getScalar
    (shifted - (Tensor.full _ (if Algebraic.isInf m then shifted.getScalar pivot
      else Context.log1p (Tensor.sum tail)))) i = _
  simp only [hfinite, Bool.false_eq_true, ↓reduceIte, sub_def, Tensor.getScalar_zipWith,
    hshift, hlog, Tensor.getScalar_full]
  ring

/-! ## Axis softmax on vectors and matrices

The axis-parametric operators move the selected axis to the innermost position and back. A vector
(axis `0`) and the key axis of a matrix (axis `1`) need no permutation, so there the operators
reduce definitionally to the vector kernels. Downstream files use these lemmas and never see how
the permutation bookkeeping is implemented. Two real identities for the cancellation-resistant
log-softmax VJP and JVP kernels come first. -/

/-- Over `ℝ`, the cancellation-resistant log-softmax VJP is `dY - exp y * ∑ⱼ dYⱼ` for every `y`,
even when `exp y` does not sum to one. -/
theorem LogSoftmax.vecBackward_eq {n : Nat} (y dY : Tensor ℝ [n]) :
    vecBackward y dY =
      dY - (Tensor.exp y *
        Tensor.full _ (Tensor.sum dY)) := by
  cases n with
  | zero =>
      apply Tensor.ext_vector
      intro i
      exact i.elim0
  | succ n =>
      let pivot : Fin (Nat.succ n) := Softmax.pivot y
      let others : Tensor ℝ [Nat.succ n] := Tensor.ofFn fun i =>
        if i = pivot then 0 else dY.getScalar i
      have hsum : Tensor.sum dY =
          dY.getScalar pivot + Tensor.sum others := by
        simp only [Tensor.sum_vector, others, Tensor.getScalar_ofFn]
        calc
          (∑ i, dY.getScalar i) = ∑ i, ((if i = pivot then dY.getScalar pivot else 0) +
              (if i = pivot then 0 else dY.getScalar i)) := by
            apply Finset.sum_congr rfl
            intro i _
            by_cases h : i = pivot <;> simp [h]
          _ = _ := by rw [Finset.sum_add_distrib]; simp
      apply Tensor.ext_vector
      intro i
      simp only [vecBackward, Tensor.getScalar_ofFn]
      change (if i = pivot then
          -(Context.expm1 (y.getScalar i)) * dY.getScalar i -
            MathFunctions.exp (y.getScalar i) * Tensor.sum others
        else dY.getScalar i - MathFunctions.exp (y.getScalar i) *
          Tensor.sum dY) = _
      simp only [sub_def, Tensor.getScalar_zipWith, Tensor.getScalar_mul,
        Tensor.exp, Tensor.getScalar_map, Tensor.getScalar_full]
      split_ifs with hi
      · rw [Context.expm1_eq_exp_sub_one, hsum, hi]
        simp only [MathFunctions.exp, Context.exp]
        ring
      · rfl

/-- Over `ℝ`, the log-softmax JVP kernel, which splits off the pivot's complementary probability,
is `dx` minus the broadcast dot product `dot (exp y) dx` for every `y`, even when `exp y` does
not sum to one. -/
theorem LogSoftmax.innermostJVP_eq {n : Nat} (y dx : Tensor ℝ [n]) :
    innermostJVP y dx =
      dx - Tensor.full _ (dot (Tensor.exp y) dx) := by
  classical
  cases n with
  | zero =>
      apply Tensor.ext_vector
      intro i
      exact i.elim0
  | succ n =>
      let pivot : Fin (n + 1) := Softmax.pivot y
      let others : Tensor ℝ [n + 1] := Tensor.ofFn fun i =>
        if i = pivot then 0 else MathFunctions.exp (y.getScalar i) * dx.getScalar i
      have hsum : dot (Tensor.exp y) dx =
          MathFunctions.exp (y.getScalar pivot) * dx.getScalar pivot + Tensor.sum others := by
        simp only [dot, Tensor.sum_vector, Tensor.getScalar_mul,
          Tensor.exp, Tensor.getScalar_map, others, Tensor.getScalar_ofFn]
        calc
          (∑ i, MathFunctions.exp (y.getScalar i) * dx.getScalar i) =
              ∑ i, ((if i = pivot then
                MathFunctions.exp (y.getScalar pivot) * dx.getScalar pivot else 0) +
                (if i = pivot then 0 else
                  MathFunctions.exp (y.getScalar i) * dx.getScalar i)) := by
            apply Finset.sum_congr rfl
            intro i _
            by_cases h : i = pivot <;> simp [h]
          _ = _ := by rw [Finset.sum_add_distrib]; simp
      apply Tensor.ext_vector
      intro i
      change ((dx - Tensor.full _ (dx.getScalar pivot)) -
        (Tensor.full _ (Context.expm1 (y.getScalar pivot) * dx.getScalar pivot +
            Tensor.sum others))).getScalar i = _
      rw [hsum, Context.expm1_eq_exp_sub_one]
      simp only [sub_def, Tensor.getScalar_zipWith,
        Tensor.getScalar_full, MathFunctions.exp]
      ring

/-- Axis-`0` softmax on a vector is the vector kernel. -/
theorem Tensor.softmax_zero_vec {n : Nat} (t : Tensor ℝ [n]) :
    Tensor.softmax t ⟨0, Nat.one_pos⟩ = Softmax.vec t := rfl

/-- Axis-`0` softmax backward on a vector is the vector kernel. -/
theorem Tensor.softmaxBackward_zero_vec {n : Nat} (x dY : Tensor ℝ [n]) :
    Tensor.softmaxBackward (α := ℝ) (s := [n]) x dY ⟨0, Nat.one_pos⟩ =
      Softmax.innermostBackward x dY := rfl

/-- Axis-`0` log-softmax on a vector is the vector kernel. -/
theorem Tensor.logSoftmax_zero_vec {n : Nat} (t : Tensor ℝ [n]) :
    Tensor.logSoftmax t ⟨0, Nat.one_pos⟩ = LogSoftmax.vec t := rfl

/-- Axis-`0` log-softmax backward on a vector is the vector kernel. -/
theorem Tensor.logSoftmaxBackward_zero_vec {n : Nat} (y dY : Tensor ℝ [n]) :
    Tensor.logSoftmaxBackward (α := ℝ) (s := [n]) y dY ⟨0, Nat.one_pos⟩ =
      LogSoftmax.innermostBackward y dY := rfl

/-- Axis-`1` softmax on a matrix is the row-wise innermost kernel. -/
theorem Tensor.softmax_one_matrix {m n : Nat} (A : Tensor ℝ [m, n]) :
    Tensor.softmax (α := ℝ) (s := [m, n]) A ⟨1, Shape.AxisInBounds.proof⟩ =
      Softmax.innermost A := rfl

/-- Row `i` of an axis-`1` matrix softmax is the vector softmax of row `i`. -/
theorem Tensor.unstack_softmax_one {m n : Nat} (A : Tensor ℝ [m, n]) (i : Fin m) :
    Tensor.unstack (Tensor.softmax (α := ℝ) (s := [m, n]) A ⟨1, Shape.AxisInBounds.proof⟩) i =
      Softmax.vec (Tensor.unstack A i) := by
  rw [softmax_one_matrix]
  exact Softmax.unstack_innermost_matrix A none i

/-! ## Probability-simplex properties -/

/-- Every coordinate of a nonempty real softmax vector is strictly positive. -/
theorem Softmax.vec_pos {n : Nat}
    (t : Tensor ℝ [Nat.succ n]) (i : Fin (Nat.succ n)) :
    0 < Tensor.getScalar (vec (α := ℝ)
        (n := Nat.succ n) t) i := by
  rw [getScalar_vec_eq_exp_div]
  exact div_pos (Real.exp_pos _) (Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty)

/-- The entries of a real softmax row sum to `1` when the mask allows a key. -/
theorem Softmax.sum_vec_mask {n : Nat} (t : Tensor ℝ [n]) (mask : Option (Tensor Bool [n]))
    (hallowed : ∃ j, allowed mask j = true) :
    (∑ j, (vec t mask).getScalar j) = 1 := by
  simp_rw [getScalar_vec]
  rw [← Finset.sum_div]
  obtain ⟨k, hk⟩ := hallowed
  refine div_self (ne_of_gt (Finset.sum_pos' (fun j _ => ?_) ⟨k, Finset.mem_univ k, ?_⟩))
  · split_ifs
    · exact (Real.exp_pos _).le
    · exact le_rfl
  · simpa [hk] using Real.exp_pos (t.getScalar k)

/-- A real softmax row has mass one when the mask allows a key and is zero otherwise. -/
theorem Softmax.sum_vec_or_zero {n : Nat} (t : Tensor ℝ [n])
    (mask : Option (Tensor Bool [n])) :
    (∑ j, (vec t mask).getScalar j) = 1 ∨ ∀ j, (vec t mask).getScalar j = 0 := by
  by_cases hallowed : ∃ j, allowed mask j = true
  · exact Or.inl (sum_vec_mask t mask hallowed)
  · right
    intro j
    have hj : allowed mask j = false := by simpa using fun h => hallowed ⟨j, h⟩
    simp [getScalar_vec, hj]

/-- The entries of a nonempty real softmax vector sum to `1`. -/
theorem Softmax.sum_vec {n : Nat}
    (t : Tensor ℝ [Nat.succ n]) :
    Tensor.sum (vec (α := ℝ)
        (n := Nat.succ n) t) = 1 := by
  rw [Tensor.sum_vector]
  exact sum_vec_mask t none ⟨0, rfl⟩

/-- Every coordinate of a real softmax row, with or without a mask, lies in the closed unit
interval. -/
theorem Softmax.vec_mem_unitInterval {n : Nat} (t : Tensor ℝ [n]) (i : Fin n)
    (mask : Option (Tensor Bool [n]) := none) :
    Tensor.getScalar (vec t mask) i ∈ Set.Icc 0 1 := by
  have hnum (j : Fin n) : 0 ≤ (if allowed mask j then Real.exp (t.getScalar j) else 0) := by
    split_ifs
    · exact (Real.exp_pos _).le
    · exact le_rfl
  rw [getScalar_vec]
  exact ⟨div_nonneg (hnum i) (Finset.sum_nonneg fun j _ => hnum j),
    div_le_one_of_le₀ (Finset.single_le_sum (fun j _ => hnum j) (Finset.mem_univ i))
      (Finset.sum_nonneg fun j _ => hnum j)⟩

/-! ## Backward conservation -/

/-- Coordinate formula for the innermost stable softmax VJP, with or without a mask: with
`y = vec x mask`, the `i`-th input gradient is `yᵢ (dYᵢ - ∑ⱼ yⱼ dYⱼ)`, which is zero on a blocked
key and on a row that blocks every key. Both theorems below start from it. -/
theorem Softmax.getScalar_innermostBackward {n : Nat}
    (x dY : Tensor ℝ [n]) (mask : Option (Tensor Bool [n])) (i : Fin n) :
    Tensor.getScalar (innermostBackward x dY mask) i =
      Tensor.getScalar (vec x mask) i *
        (Tensor.getScalar dY i -
          ∑ j, Tensor.getScalar (vec x mask) j *
            Tensor.getScalar dY j) := by
  change Tensor.getScalar (match pivot? x mask with
    | none => Tensor.full _ 0
    | some p => vecBackward (vec x mask) dY (dY.getScalar p)) i = _
  rcases hp : pivot? x mask with _ | p
  · have hvec : vec x mask = Tensor.full _ 0 := by
      unfold vec
      rw [hp]
    simp [hvec]
  let anchor := dY.getScalar p
  let y := vec x mask
  let centered := dY - Tensor.full _ anchor
  have hcoord (j : Fin n) : centered.getScalar j = dY.getScalar j - anchor := by
    simp [centered, sub_def]
  have hmass : (∑ j, y.getScalar j) = 1 :=
    sum_vec_mask x mask ⟨p, (pivot?_spec id (fun _ _ => Iff.rfl) x mask hp).1⟩
  have hs : Tensor.sum (centered * y) =
      (∑ j, y.getScalar j * dY.getScalar j) - anchor := by
    rw [Tensor.sum_vector]
    simp_rw [Tensor.getScalar_mul, hcoord, mul_comm (_ - anchor), mul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hmass, one_mul]
  change (y * (centered - (Tensor.full _ (Tensor.sum
      (centered * y))))).getScalar i = _
  rw [Tensor.getScalar_mul, sub_def, Tensor.getScalar_zipWith, hcoord, hs]
  simp only [Tensor.getScalar_full]
  change y.getScalar i * (_ - _) = y.getScalar i * _
  ring

/-- The stable softmax VJP is tangent to the probability simplex: its coordinates sum to zero.

`Tensor.softmaxBackward` along axis `0` is the vector VJP that the spec and tape layers use, and
the sum vanishes because the stable forward weights sum to one. The theorem is stated for this
tensor definition, which is separate from the analytic `EuclideanSpace` presentation of the same
derivative. -/
theorem Tensor.sum_softmaxBackward {n : Nat}
    (x dY : Tensor ℝ [Nat.succ n]) :
    Tensor.sum
      (Tensor.softmaxBackward (α := ℝ) (s := [Nat.succ n]) x dY ⟨0, Nat.one_pos⟩) = 0 := by
  have hy : (∑ i, Tensor.getScalar (Softmax.vec x) i) = 1 := by
    simpa [sum_vector] using Softmax.sum_vec x
  -- `∑ᵢ yᵢ (dYᵢ - S) = S - (∑ᵢ yᵢ) S = 0` because the forward weights sum to one.
  rw [softmaxBackward_zero_vec, sum_vector]
  simp_rw [Softmax.getScalar_innermostBackward, mul_sub, Finset.sum_sub_distrib,
    ← Finset.sum_mul, hy, one_mul, sub_self]

/-- Coordinatewise bound for the concrete stable softmax VJP.

If every upstream coordinate has magnitude at most `G`, each input-gradient coordinate has
magnitude at most `2G`. The estimate does not grow with the axis length because the softmax output
is a nonnegative vector of total mass one. -/
theorem Tensor.abs_softmaxBackward_le {n : Nat}
    (x dY : Tensor ℝ [Nat.succ n]) (G : ℝ)
    (hdY : ∀ i, |Tensor.getScalar dY i| ≤ G) (i : Fin (Nat.succ n)) :
    |Tensor.getScalar
      (Tensor.softmaxBackward (α := ℝ) (s := [Nat.succ n]) x dY ⟨0, Nat.one_pos⟩) i| ≤
        2 * G := by
  rw [softmaxBackward_zero_vec, Softmax.getScalar_innermostBackward]
  set y := Softmax.vec (α := ℝ) (n := Nat.succ n) x
  set S := ∑ j, Tensor.getScalar y j * Tensor.getScalar dY j
  have hyPos : ∀ j, 0 < Tensor.getScalar y j := fun j => Softmax.vec_pos x j
  have hySum : (∑ j, Tensor.getScalar y j) = 1 := by
    simpa [y, sum_vector] using Softmax.sum_vec x
  -- The weighted mean `S` of the upstream coordinates is bounded by `G`.
  have hSAbs : |S| ≤ G := by
    calc
      |S| ≤ ∑ j, |Tensor.getScalar y j * Tensor.getScalar dY j| :=
        Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j, Tensor.getScalar y j * |Tensor.getScalar dY j| := by
        refine Finset.sum_congr rfl ?_
        intro j _
        rw [abs_mul, abs_of_pos (hyPos j)]
      _ ≤ ∑ j, Tensor.getScalar y j * G :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hdY j) (le_of_lt (hyPos j))
      _ = G := by rw [← Finset.sum_mul, hySum, one_mul]
  have hyLeOne : Tensor.getScalar y i ≤ 1 :=
    (Softmax.vec_mem_unitInterval x i).2
  have hdiff : |Tensor.getScalar dY i - S| ≤ 2 * G := by
    calc
      |Tensor.getScalar dY i - S| ≤ |Tensor.getScalar dY i| + |S| :=
        abs_sub _ _
      _ ≤ G + G := add_le_add (hdY i) hSAbs
      _ = 2 * G := by ring
  rw [abs_mul, abs_of_pos (hyPos i)]
  calc
    Tensor.getScalar y i * |Tensor.getScalar dY i - S| ≤
        1 * |Tensor.getScalar dY i - S| :=
      mul_le_mul_of_nonneg_right hyLeOne (abs_nonneg _)
    _ ≤ 1 * (2 * G) := mul_le_mul_of_nonneg_left hdiff zero_le_one
    _ = 2 * G := one_mul _

/-- Each row of the axis-`1` softmax of a score matrix sums to `1` when there is at least one
key. -/
theorem Tensor.sum_softmax_row {nQ nK : Nat} (hK : nK ≠ 0)
    (scores : Tensor ℝ [nQ, nK]) (i : Fin nQ) :
    Tensor.sum
        (Tensor.unstack
          (Tensor.softmax (α := ℝ) (s := [nQ, nK]) scores ⟨1, Shape.AxisInBounds.proof⟩) i)
      = 1 := by
  cases nK with
  | zero => exact (hK rfl).elim
  | succ nK' =>
      rw [Tensor.unstack_softmax_one]
      exact Softmax.sum_vec (Tensor.unstack scores i)

/-- Coordinate formula for the weighted softmax Jacobian, without a normalization assumption. -/
theorem Softmax.getScalar_backwardFromWeights {n : Nat}
    (weights gradient : Tensor ℝ [n]) (i : Fin n) :
    (backwardFromWeights weights gradient).getScalar i =
      weights.getScalar i *
        (gradient.getScalar i - ∑ j, weights.getScalar j * gradient.getScalar j) := by
  cases n with
  | zero => exact Fin.elim0 i
  | succ n =>
      simp only [backwardFromWeights, Bool.false_eq_true, ↓reduceIte,
        Tensor.getScalar_mul, sub_def, Tensor.getScalar_zipWith,
        Tensor.getScalar_full, Tensor.sum_vector]
      congr 2
      exact Finset.sum_congr rfl fun j _ => mul_comm _ _

/-- For normalized weights or an all-zero masked row, the weighted softmax VJP, centered or not,
equals the uncentered VJP of the upstream gradient shifted by any constant `anchor`.

Because the anchor is arbitrary, it may come from the rounded execution and need not sit where
the exact weights peak. Numerical bounds can then charge the centering subtraction that actually
ran, without assuming that both executions pick the same coordinate.
-/
theorem Softmax.backwardFromWeights_shift {n : Nat}
    (weights gradient : Tensor ℝ [n]) (anchor : ℝ)
    (hmass : (∑ j, weights.getScalar j) = 1 ∨ ∀ j, weights.getScalar j = 0)
    (center : Bool := false) :
    backwardFromWeights weights gradient (center := center) =
      backwardFromWeights weights
        (gradient - Tensor.full _ anchor) := by
  cases n with
  | zero =>
      apply Tensor.ext_vector
      intro i
      exact Fin.elim0 i
  | succ n =>
      let formula (a : ℝ) := weights *
        ((gradient - Tensor.full _ a) -
          (Tensor.full _ (Tensor.sum
            ((gradient - Tensor.full _ a) * weights))))
      have hformula (a : ℝ) : formula a =
          backwardFromWeights weights gradient := by
        apply Tensor.ext_vector
        intro i
        rw [getScalar_backwardFromWeights]
        simp only [formula, Tensor.getScalar_mul, sub_def,
          Tensor.getScalar_zipWith, Tensor.getScalar_full,
          Tensor.sum_vector]
        rcases hmass with hmass | hzero
        · simp_rw [sub_mul]
          rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hmass, mul_one]
          have hcomm : (∑ j, gradient.getScalar j * weights.getScalar j) =
              ∑ j, weights.getScalar j * gradient.getScalar j :=
            Finset.sum_congr rfl fun j _ => mul_comm _ _
          rw [hcomm]
          ring
        · rw [hzero i]
          simp
      have hright :
          backwardFromWeights weights
            (gradient - Tensor.full _ anchor) = formula anchor := by
        rfl
      rw [hright, hformula anchor]
      cases center with
      | false => rfl
      | true =>
          let pivot : Fin (Nat.succ n) := Softmax.pivot weights
          exact hformula (gradient.getScalar pivot)

/-- The innermost-axis softmax VJP is the uncentered weighted VJP at the softmax weights of the
upstream gradient shifted by any constant `anchor`.

The shift cancels because the weights sum to one, so the anchor need not come from the real
argmax: the rounded-real bound uses the upstream coordinate at the rounded pivot.
-/
theorem Tensor.softmaxBackward_eq_backwardFromWeights {n : Nat} (x dY : Tensor ℝ [Nat.succ n])
    (anchor : ℝ) :
    Tensor.softmaxBackward x dY ⟨0, Shape.AxisInBounds.proof⟩ =
      Softmax.backwardFromWeights (Softmax.vec x)
        (dY - Tensor.full _ anchor) := by
  let y := Softmax.vec x
  let shifted := dY - Tensor.full _ anchor
  have hcoord (j : Fin (Nat.succ n)) : shifted.getScalar j = dY.getScalar j - anchor := by
    simp [shifted, sub_def]
  have hmass : (∑ j, y.getScalar j) = 1 := by
    simpa [Tensor.sum_vector, y] using Softmax.sum_vec x
  have hdot : Tensor.sum (shifted * y) =
      (∑ j, y.getScalar j * dY.getScalar j) - anchor := by
    rw [Tensor.sum_vector]
    simp_rw [getScalar_mul, hcoord, mul_comm (_ - anchor), mul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hmass, one_mul]
  apply Tensor.ext_vector
  intro i
  rw [Tensor.softmaxBackward_zero_vec, Softmax.getScalar_innermostBackward]
  change _ = (y * (shifted -
    Tensor.full _ (Tensor.sum (shifted * y)))).getScalar i
  rw [getScalar_mul, sub_def, Tensor.getScalar_zipWith, hcoord, hdot]
  simp only [Tensor.getScalar_full]
  change y.getScalar i * _ = y.getScalar i * _
  ring

end TorchLean
