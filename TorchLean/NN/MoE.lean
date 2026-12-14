/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax
public import TorchLean.Tensor.Layers.MoE
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Group.List.Basic

/-!
# Mixture of experts

The facts behind the choices in `TorchLean.Tensor.Layers.MoE`, in three groups.

* Routing keeps exactly `min k E` experts, and every kept expert beats every expert it displaces
  (`card_isKept`, `isRankedAheadOf_of_isKept`), whenever the ranking `above` of the scores is a
  strict weak order (`StrictWeakOrder`). Real numbers satisfy this (`strictWeakOrder_real`), and so
  do IEEE numbers, on which `+0` and `-0` tie and NaN ranks below every other number and ties NaN.
* Which experts are kept depends only on how the scores rank (`isKept_congr`). Over `ℝ` the
  softmax preserves every comparison, so routing on probabilities, as Mixtral does, keeps the
  experts with the largest logits (`isKept_softmax`), and the gates are the softmax of the kept
  logits (`getScalar_gates_softmax`). Rounding breaks this with floats: in binary32 the
  logits `0` and `2⁻³⁰` have the same probability, so routing on probabilities keeps expert `0`
  and routing on logits keeps expert `1`. Over `ℝ` the top-1 mask keeps one largest score, so a
  fiber's scores times their top-1 mask sum to its maximum (`sum_mul_topkMaskVec_one`).
* Over `ℝ` Mixtral's sparse block, which runs only the kept experts, equals the dense layer, which
  runs every expert (`forward_sparse`).

A token's output depends only on that token, so splitting a batch into parts does not change the
outputs. An expert capacity counted in each part, as in the Switch Transformer (Fedus, Zoph and
Shazeer, Section 2.2), breaks this: when an expert has one slot left in each part, two tokens routed
to it are both kept when they lie in two parts, but in one part the second is dropped. A balancing
loss computed on each part's tokens, also from Section 2.2, depends on the split as well, though it
changes the training loss and not the tokens' outputs. Counted per work unit, a fixed set of tokens,
the capacity and the loss are functions of the unit again.

References:
- William Fedus, Barret Zoph and Noam Shazeer (2022), "Switch Transformers: Scaling to Trillion
  Parameter Models with Simple and Efficient Sparsity", Journal of Machine Learning Research 23,
  arXiv:2101.03961, Section 2.2.
-/

@[expose] public section

open scoped BigOperators

namespace TorchLean.Context
variable {α : Type} [Context α]

/-- `Context.isGreater x y` is `true` exactly when `x > y`. -/
theorem isGreater_eq_true {x y : α} : Context.isGreater x y = true ↔ x > y := by
  simp [Context.isGreater]

/-- `Context.isGreater x y` is `false` exactly when `x > y` fails. -/
theorem isGreater_eq_false {x y : α} :
    Context.isGreater x y = false ↔ ¬ x > y := by
  rw [← Context.isGreater_eq_true, Bool.not_eq_true]

end TorchLean.Context

namespace TorchLean.MoE
open TorchLean.Tensor
section Routing
variable {α : Type} [Context α]

/-- Over `ℝ` a score ranks above another exactly when it is larger. -/
theorem above_eq_true_real {a b : ℝ} : above a b = true ↔ a > b := by
  simp [above, Context.isGreater_eq_true]

/-- Expert `j` beats expert `i` exactly when the score of `j` ranks above that of `i`, or `j < i`
and the score of `i` does not rank above that of `j`. -/
theorem isRankedAheadOf_eq_true {E : ℕ} {scores : Fin E → α} {j i : Fin E} :
    isRankedAheadOf scores j i = true ↔
      above (scores j) (scores i) = true ∨ (j < i ∧ above (scores i) (scores j) = false) := by
  simp [isRankedAheadOf]

/-- The ranking `above` of `scores` is a strict weak order: no score ranks above itself, `above`
is transitive, and whenever `a` ranks above `c` every other score ranks below `a` or above `c`. -/
structure StrictWeakOrder {E : ℕ} (scores : Fin E → α) : Prop where
  /-- No score ranks above itself. -/
  irrefl : ∀ i, above (scores i) (scores i) = false
  /-- `above` is transitive. -/
  trans : ∀ a b c, above (scores a) (scores b) = true → above (scores b) (scores c) = true →
    above (scores a) (scores c) = true
  /-- If `a` ranks above `c`, every other score ranks below `a` or above `c`. -/
  split : ∀ a b c, above (scores a) (scores c) = true →
    above (scores a) (scores b) = true ∨ above (scores b) (scores c) = true

/-- Real scores are ranked by a strict weak order. -/
theorem strictWeakOrder_real {E : ℕ} (scores : Fin E → ℝ) : StrictWeakOrder scores where
  irrefl _ := Bool.eq_false_iff.mpr fun h => lt_irrefl _ (above_eq_true_real.mp h)
  trans _ _ _ hab hbc :=
    above_eq_true_real.mpr (lt_trans (above_eq_true_real.mp hbc) (above_eq_true_real.mp hab))
  split a b c hac := by
    rcases lt_or_ge (scores b) (scores a) with h | h
    · exact Or.inl (above_eq_true_real.mpr h)
    · exact Or.inr (above_eq_true_real.mpr (lt_of_lt_of_le (above_eq_true_real.mp hac) h))

variable {E : ℕ} {scores : Fin E → α}

/-- Under a strict weak order no expert beats itself. -/
theorem isRankedAheadOf_self (h : StrictWeakOrder scores) (i : Fin E) :
    isRankedAheadOf scores i i = false := by
  cases hb : isRankedAheadOf scores i i
  · rfl
  · rcases isRankedAheadOf_eq_true.mp hb with hb | ⟨hlt, _⟩
    · simp [h.irrefl i] at hb
    · exact absurd hlt (lt_irrefl i)

/-- Of two different experts, one beats the other. -/
theorem isRankedAheadOf_total (scores : Fin E → α) {i j : Fin E} (hij : i ≠ j) :
    isRankedAheadOf scores i j = true ∨ isRankedAheadOf scores j i = true := by
  rw [isRankedAheadOf_eq_true, isRankedAheadOf_eq_true]
  by_cases h₁ : above (scores i) (scores j) = true
  · exact Or.inl (Or.inl h₁)
  by_cases h₂ : above (scores j) (scores i) = true
  · exact Or.inr (Or.inl h₂)
  rcases lt_or_gt_of_ne hij with h | h
  · exact Or.inl (Or.inr ⟨h, Bool.eq_false_iff.mpr h₂⟩)
  · exact Or.inr (Or.inr ⟨h, Bool.eq_false_iff.mpr h₁⟩)

/-- Under a strict weak order beating is transitive. -/
theorem isRankedAheadOf_trans (h : StrictWeakOrder scores) {a b c : Fin E}
    (hab : isRankedAheadOf scores a b = true)
    (hbc : isRankedAheadOf scores b c = true) : isRankedAheadOf scores a c = true := by
  rw [isRankedAheadOf_eq_true] at hab hbc ⊢
  rcases hab with hab | ⟨hab, nba⟩ <;> rcases hbc with hbc | ⟨hbc, ncb⟩
  · exact Or.inl (h.trans _ _ _ hab hbc)
  · rcases h.split a c b hab with h' | h'
    · exact Or.inl h'
    · simp [ncb] at h'
  · rcases h.split b a c hbc with h' | h'
    · simp [nba] at h'
    · exact Or.inl h'
  · refine Or.inr ⟨lt_trans hab hbc, Bool.eq_false_iff.mpr fun hca => ?_⟩
    rcases h.split c b a hca with h' | h'
    · simp [ncb] at h'
    · simp [nba] at h'

/-- Under a strict weak order the rank of every expert is below the number `E` of experts. -/
theorem rank_lt (h : StrictWeakOrder scores) (i : Fin E) : rank scores i < E := by
  unfold rank
  calc _ < (Finset.univ : Finset (Fin E)).card :=
        Finset.card_lt_card (Finset.filter_ssubset.mpr ⟨i, Finset.mem_univ i, by
          simp [isRankedAheadOf_self h]⟩)
    _ = E := by simp

/-- An expert that beats another has the smaller rank. -/
theorem rank_lt_rank (h : StrictWeakOrder scores) {i i' : Fin E}
    (hb : isRankedAheadOf scores i i' = true) :
    rank scores i < rank scores i' := by
  unfold rank
  have hsub : (Finset.univ.filter fun j => isRankedAheadOf scores j i = true) ⊆
      Finset.univ.filter fun j => isRankedAheadOf scores j i' = true := by
    intro j hj
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
    exact isRankedAheadOf_trans h hj hb
  exact Finset.card_lt_card
    ((Finset.ssubset_iff_of_subset hsub).mpr ⟨i, by simp [hb], by simp [isRankedAheadOf_self h]⟩)

/-- Different experts have different ranks, so the ranks are `0, …, E - 1` in some order. -/
theorem rank_injective (h : StrictWeakOrder scores) : Function.Injective (rank scores) := by
  intro i i' heq
  by_contra hne
  rcases isRankedAheadOf_total scores hne with hb | hb
  · exact (rank_lt_rank h hb).ne heq
  · exact (rank_lt_rank h hb).ne heq.symm

/-- Routing keeps exactly `min k E` experts. -/
theorem card_isKept (h : StrictWeakOrder scores) (k : ℕ) :
    (Finset.univ.filter fun i => isKept k scores i = true).card = min k E := by
  let r : Fin E → Fin E := fun i => ⟨rank scores i, rank_lt h i⟩
  have hr : Function.Bijective r :=
    Finite.injective_iff_bijective.mp fun i i' hii' => rank_injective h (congrArg Fin.val hii')
  rw [← Fin.card_filter_val_lt.trans (min_comm E k)]
  exact Finset.card_equiv (Equiv.ofBijective r hr) fun i => by simp [isKept, r]

/-- The list of kept experts has `min k E` entries. -/
theorem length_keptExperts (h : StrictWeakOrder scores) (k : ℕ) :
    (keptExperts k scores).length = min k E := by
  rw [← card_isKept h k, keptExperts,
    ← List.toFinset_card_of_nodup ((List.nodup_finRange E).filter _)]
  congr 1
  ext i
  simp

/-- Every kept expert beats every expert that is not kept. -/
theorem isRankedAheadOf_of_isKept (h : StrictWeakOrder scores) {k : ℕ} {i i' : Fin E}
    (hi : isKept k scores i = true) (hi' : isKept k scores i' = false) :
    isRankedAheadOf scores i i' = true := by
  simp only [isKept, decide_eq_true_eq, decide_eq_false_iff_not, not_lt] at hi hi'
  have hne : i ≠ i' := by
    rintro rfl
    omega
  rcases isRankedAheadOf_total scores hne with hb | hb
  · exact hb
  · exact absurd (rank_lt_rank h hb) (by omega)

/-- Over `ℝ`: a kept expert's score is at least that of every expert it displaces, and larger
unless the displaced expert has the larger index. -/
theorem isKept_dominates {scores : Fin E → ℝ} {k : ℕ} {i i' : Fin E}
    (hi : isKept k scores i = true) (hi' : isKept k scores i' = false) :
    scores i' < scores i ∨ (scores i' = scores i ∧ i < i') := by
  rcases isRankedAheadOf_eq_true.mp
      (isRankedAheadOf_of_isKept (strictWeakOrder_real scores) hi hi') with
    h | ⟨hlt, hle⟩
  · exact Or.inl (above_eq_true_real.mp h)
  · replace hle : ¬ scores i' > scores i := fun h' =>
      absurd (above_eq_true_real.mpr h') (by simp [hle])
    rcases lt_or_ge (scores i') (scores i) with h | h
    · exact Or.inl h
    · exact Or.inr ⟨le_antisymm (not_lt.mp hle) h, hlt⟩

/-- Two score vectors that rank alike keep the same experts. -/
theorem isKept_congr {β : Type} [Context β] {t : Fin E → β}
    (h : ∀ i j, above (t i) (t j) = above (scores i) (scores j)) (k : ℕ) :
    isKept k t = isKept k scores := by
  have hb : isRankedAheadOf t = isRankedAheadOf scores := by
    funext j i
    simp only [isRankedAheadOf, h]
  have hr : rank t = rank scores := by
    funext i
    unfold rank
    congr 1
    ext j
    simp only [Finset.mem_filter, hb]
  funext i
  simp only [isKept, hr]

end Routing

/-! ## Gates over the reals -/

section Gates

variable {E : ℕ}

/-- Over `ℝ` the softmax preserves every comparison, so routing on the probabilities keeps the
experts with the largest logits. -/
theorem isKept_softmax (k : ℕ) (logits : Tensor ℝ [E]) :
    isKept k (fun e => (Tensor.softmax logits ⟨0, Nat.one_pos⟩).getScalar e) =
      isKept k fun e => logits.getScalar e := by
  cases E with
  | zero =>
      funext i
      exact i.elim0
  | succ n =>
      apply isKept_congr
      intro i j
      apply Bool.eq_iff_iff.mpr
      rw [above_eq_true_real, above_eq_true_real, Tensor.softmax_zero_vec,
        Softmax.getScalar_vec_eq_exp_div,
        Softmax.getScalar_vec_eq_exp_div]
      have hZ : 0 < ∑ j, Real.exp (logits.getScalar j) :=
        Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
      rw [gt_iff_lt, gt_iff_lt, div_lt_div_iff_of_pos_right hZ, Real.exp_lt_exp]

private theorem getScalar_topkMaskVec (k : ℕ) (scores : Tensor ℝ [E]) (e : Fin E) :
    (topkMaskVec k scores).getScalar e =
      if isKept k (fun j => scores.getScalar j) e then 1 else 0 := by
  simp [topkMaskVec]

/-- Over `ℝ`, the top-1 mask keeps exactly one score, a largest one, so the scores times their
mask sum to the largest score. On every fiber over `ℝ`, then, the largest magnitude as one maximum
reduction (`nn.functional.largestMagnitude`) equals the magnitudes times their `topkMask` of one
entry, summed. With floats the two can differ: the masked sum is NaN on a
fiber with two infinite magnitudes (`∞ · 0`). -/
theorem sum_mul_topkMaskVec_one (hE : 0 < E) (scores : Tensor ℝ [E]) :
    ∑ j, scores.getScalar j * (topkMaskVec 1 scores).getScalar j =
      Finset.univ.sup' ⟨⟨0, hE⟩, Finset.mem_univ _⟩ fun j => scores.getScalar j := by
  set f := fun j => scores.getScalar j
  obtain ⟨i, hi⟩ := Finset.card_eq_one.mp
    ((card_isKept (strictWeakOrder_real f) 1).trans (min_eq_left hE))
  have hkept : ∀ j, isKept 1 f j = true ↔ j = i := fun j => by
    simpa using congrArg (j ∈ ·) hi
  have hdrop : ∀ j, j ≠ i → isKept 1 f j = false := fun j hj => by
    cases h : isKept 1 f j
    · rfl
    · exact absurd ((hkept j).1 h) hj
  have hsum : ∑ j, scores.getScalar j * (topkMaskVec 1 scores).getScalar j = f i := by
    rw [Finset.sum_eq_single i (fun j _ hj => by simp [getScalar_topkMaskVec, f, hdrop j hj])
      (by simp)]
    simp [getScalar_topkMaskVec, f, (hkept i).2 rfl]
  rw [hsum]
  refine le_antisymm (Finset.le_sup' f (Finset.mem_univ i)) (Finset.sup'_le _ _ fun j _ => ?_)
  by_cases hj : j = i
  · rw [hj]
  · rcases isKept_dominates ((hkept i).2 rfl) (hdrop j hj) with h | ⟨h, _⟩
    · exact h.le
    · exact h.le

/-- The kept experts as a finite set. -/
noncomputable abbrev keptSet (k : ℕ) (scores : Fin E → ℝ) : Finset (Fin E) :=
  Finset.univ.filter fun e => isKept k scores e = true

/-- Over `ℝ`, the gate of expert `e` is its probability divided by the total probability of the
kept experts, or zero when `e` is not kept. -/
theorem getScalar_gates (k : ℕ) (logits : Tensor ℝ [E]) (e : Fin E) :
    let p := fun j => (Tensor.softmax logits ⟨0, Nat.one_pos⟩).getScalar j
    (gates k logits).getScalar e =
      if isKept k p e then p e / ∑ j ∈ keptSet k p, p j else 0 := by
  intro p
  have hsum : Tensor.sum
      (Tensor.softmax logits ⟨0, Nat.one_pos⟩ *
        topkMaskVec k (Tensor.softmax logits ⟨0, Nat.one_pos⟩)) = ∑ j ∈ keptSet k p, p j := by
    rw [Tensor.sum_vector, Finset.sum_filter]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [mul_def, Tensor.getScalar_zipWith, getScalar_topkMaskVec]
    split <;> simp [p]
  simp only [gates]
  rw [hsum]
  simp only [div_def, Tensor.getScalar_zipWith, mul_def, getScalar_topkMaskVec]
  simp only [Tensor.getScalar_full]
  split <;> simp [p]

/-- Over `ℝ`, the gates are the softmax of the logits of the kept experts, the experts with the
largest logits. -/
theorem getScalar_gates_softmax (k : ℕ) (logits : Tensor ℝ [E]) (e : Fin E) :
    let l := fun j => logits.getScalar j
    (gates k logits).getScalar e =
      if isKept k l e then Real.exp (l e) / ∑ j ∈ keptSet k l, Real.exp (l j) else 0 := by
  intro l
  have hset :
      keptSet k (fun j =>
          (Tensor.softmax logits ⟨0, Nat.one_pos⟩).getScalar j) = keptSet k l := by
    simp only [keptSet, isKept_softmax, l]
  rw [getScalar_gates, hset, isKept_softmax]
  cases E with
  | zero => exact e.elim0
  | succ n =>
      split
      · simp only [Tensor.softmax_zero_vec, Softmax.getScalar_vec_eq_exp_div,
          ← Finset.sum_div]
        have hZ : (∑ j, Real.exp (logits.getScalar j)) ≠ 0 :=
          (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty).ne'
        rw [div_div_div_cancel_right₀ hZ]
      · rfl

/-- Over `ℝ`, with at least one expert kept, the gates are nonnegative and sum to one. -/
theorem gates_simplex (k : ℕ) (hk : 0 < k) (hE : 0 < E) (logits : Tensor ℝ [E]) :
    (∀ e, 0 ≤ (gates k logits).getScalar e) ∧
      ∑ e, (gates k logits).getScalar e = 1 := by
  set l := fun j => logits.getScalar j
  have hpos : 0 < ∑ j ∈ keptSet k l, Real.exp (l j) := by
    apply Finset.sum_pos (fun _ _ => Real.exp_pos _)
    rw [← Finset.card_pos, card_isKept (strictWeakOrder_real l)]
    exact lt_min hk hE
  refine ⟨fun e => ?_, ?_⟩
  · rw [getScalar_gates_softmax]
    split
    · exact div_nonneg (Real.exp_pos _).le hpos.le
    · exact le_rfl
  · simp_rw [getScalar_gates_softmax]
    rw [← Finset.sum_filter, ← Finset.sum_div]
    exact div_self hpos.ne'

end Gates

/-! ## The dense layer is the sparse block -/

section Dense

variable {E : ℕ} {s : Shape}

private theorem foldl_add_apply {ι : Type} (f : ι → Tensor ℝ s) (l : List ι) (a : Tensor ℝ s)
    (c : s.Coord) :
    (l.foldl (fun acc e => acc + f e) a) c = a c + (l.map fun e => f e c).sum := by
  induction l generalizing a with
  | nil => simp
  | cons e l ih =>
      rw [List.foldl_cons, ih]
      simp [add_def, add_assoc]

private theorem sum_map_filter {ι : Type} (q : ι → Bool) (f : ι → ℝ) (l : List ι) :
    ((l.filter q).map f).sum = (l.map fun e => if q e then f e else 0).sum := by
  simpa using (List.sum_map_ite (fun e => q e) f (fun _ => (0 : ℝ)) l).symm

/-- One coordinate of the combined output, over `ℝ`. -/
theorem combine_apply (gates : Tensor ℝ [E]) (outputs : Fin E → Tensor ℝ s) (c : s.Coord) :
    combine gates outputs c = ∑ e, gates.getScalar e * outputs e c := by
  rw [combine, foldl_add_apply, ← Fin.sum_univ_def]
  simp [mul_def]

/-- Over `ℝ`, Mixtral's sparse block computes exactly the dense layer. -/
theorem forward_sparse {σ : Shape} (k : ℕ)
    (router : Tensor ℝ σ → Tensor ℝ [E]) (experts : Fin E → Tensor ℝ σ → Tensor ℝ s)
    (x : Tensor ℝ σ) :
    forward k router experts x (sparse := true) = forward k router experts x := by
  apply Tensor.ext
  intro c
  let p := fun j => (Tensor.softmax (router x) ⟨0, Nat.one_pos⟩).getScalar j
  have htotal : (keptExperts k p).foldl (fun acc e => acc + p e) 0 = ∑ j ∈ keptSet k p, p j := by
    rw [← List.foldl_map (f := p) (g := fun a b : ℝ => a + b), ← List.sum_eq_foldl, keptExperts,
      sum_map_filter, ← Fin.sum_univ_def, Finset.sum_filter]
  simp only [forward, ite_true, Bool.false_eq_true, ite_false, keptGates, List.foldl_map]
  show ((keptExperts k p).foldl
      (fun acc e => acc + (experts e x *
        Tensor.full _ (p e / (keptExperts k p).foldl (fun acc e => acc + p e) 0)))
      (Tensor.full _ 0)) c = combine (gates k (router x)) (fun e => experts e x) c
  symm
  rw [combine_apply, foldl_add_apply, htotal, keptExperts, sum_map_filter, ← Fin.sum_univ_def]
  simp only [Tensor.full_apply, zero_add]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [getScalar_gates]
  split <;> simp [mul_def, Tensor.full_apply, p, mul_comm]

end Dense

end TorchLean.MoE
