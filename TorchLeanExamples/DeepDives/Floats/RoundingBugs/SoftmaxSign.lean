/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.DeepDives.Floats.RoundingBugs
public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Autograd -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxShift
import TorchLean.NN.Softmax.Correctness
import TorchLean.Verify.RuntimeApprox.Roundoff.CrossEntropy

/-!
# The sign of the cross-entropy gradient

With upstream `-e_t`, the log-softmax pullback `LogSoftmax.vecBackward` has a finite, negative
entry at the target `t` and finite, nonnegative entries elsewhere, for every IEEE format and every
length, with no condition on the length times the unit roundoff, wherever the log-probabilities `y`
are finite and nonpositive and either `t` is the pivot and `y_t < 0` (`pullback_sign_of_pivot`) or
`t` is not the pivot and the computed `exp y_t` is below one (`pullback_sign_of_exp_lt_one`).
Elsewhere the target entry can be zero: one class with `y = [0]` gives `expm1 0 = 0`. Both sums
of the upstream that the pullback forms are exact: the row sums to `-1`, and away from the pivot it
sums to zero or to `-1`. So when `t` is the pivot its entry is the correctly rounded
`expm1` of its log-probability, negative because that log-probability is, and the other entries
are correctly rounded exponentials. When `t` is not the pivot its entry rounds `exp y_t - 1`
once and is negative when the computed exponential is below one. `roundoff` proves both
theorems.

The cross-entropy gradient `Tensor.crossEntropyBackwardInput .logits` of a one-hot target is this
pullback at the computed log-probabilities `Tensor.logSoftmax x dim .twoLevel`. For finite logits
with two or more classes they are negative wherever the forward computation is finite, provided that
whenever the computed tail is zero, the computed exponential of the log-sum-exp of the other classes
is finite and positive and every entry of the two-level result is finite: on the one-level branch
the failed test `LogSoftmax.isTwoLevelCandidate` then makes the computed tail positive
(`Roundoff.CrossEntropy.twoLevelVec_neg`). So the summed gradient has these signs when, as above,
`t` is the pivot of those log-probabilities or their computed `exp y_t` is below one: a negative
`y_t` alone does not make its rounded exponential below one (`gradient_sign`). Mean reduction
divides each entry once by the slice count `m`: the entries stay finite, nonpositive at the target
and nonnegative elsewhere, and the target entry stays negative when `η < |g_t| / m`. For a single
class slice the division is exact.

At the logits `[9, -9, -9]` the kernel decides every condition in binary32, bfloat16 and binary16,
and in bfloat16 also for a batch of two rows. In binary32 the standard formulas of
`SoftmaxCollapse` give the target gradient at these logits the value zero. In binary16 each
computed `exp (-18)` of the tail is zero, so the one-level formula gives the target gradient the
value zero, while the two-level normalizer keeps it at `-2⁻²⁴` (`binary16_toRat?`). The theorem
also specializes to bfloat16 logits over a vocabulary of 50257 classes, where the length times the
unit roundoff is about 196. In the IEEE format with exponent width 3 and fraction width 5, at the
logits `[0, -6, …, -6]` of 18 classes, the computed sum of the sixteen exponentials of the other
classes overflows. `LogSoftmax.log1pSum` takes its `log1p` from the halved exponentials, so
the log-probability of class `0` is the two-level `-5/128` and not the one-level zero.
-/

@[expose] public section

namespace TorchLeanExamples.DeepDives.Floats.RoundingBugs
open TorchLean

namespace SoftmaxSign

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open TorchLean.Roundoff

/-! ## Rows of a batch -/

section Rows

variable {α : Type} [Storage α] [Context α]

/-- Row `b` of the cross-entropy gradient of a batch of class rows is the summed cross-entropy
gradient of that row, each entry divided once by the batch's slice count. -/
theorem unstack_crossEntropyBackwardInput {batch n : Nat}
    (logits target : Tensor α [batch, n]) (b : Fin batch) (i : Fin n) :
    (Tensor.unstack (Tensor.crossEntropyBackwardInput .logits logits target ⟨1,
        by exact Nat.one_lt_succ_succ _⟩) b).getScalar i =
      (Tensor.map
          (Algebraic.divNat · (Tensor.axisMeanDenominator [batch, n] ⟨1, Shape.AxisInBounds.proof⟩))
        (Tensor.crossEntropyBackwardInput .logits (Tensor.unstack logits b)
            (Tensor.unstack target b)
          ⟨0, by exact Nat.zero_lt_succ _⟩ .sum)).getScalar i := by
  change (Tensor.unstack (Tensor.map (Algebraic.divNat · _) (Tensor.stackLeading fun b =>
      LogSoftmax.vecBackward
        (Tensor.unstack
          (Tensor.stackLeading fun b =>
            Tensor.logSoftmax (Tensor.unstack logits b) ⟨0, Nat.one_pos⟩ .twoLevel) b)
        (Tensor.unstack (Tensor.map (fun x => -x) target) b))) b).getScalar i = _
  simp only [Tensor.unstack_map, Tensor.unstack_stackLeading]
  rfl

end Rows

section General

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-! ## Division by the slice count -/

/-- A finite value divided by the count one is finite and keeps its real value. -/
private theorem divNat_one_of_isFinite {g : Value} (hformat : format.isIEEE = true)
    (hg : ExecFloat.Binary.isFinite g = true) :
    ExecFloat.Binary.isFinite (Algebraic.divNat g 1) = true ∧
      ExecFloat.Binary.toReal (Algebraic.divNat g 1) = ExecFloat.Binary.toReal g := by
  refine ⟨isFinite_divNat hformat (by norm_num) hg, ?_⟩
  rw [toReal_divNat hformat (by norm_num) hg, Nat.cast_one, div_one]
  exact Model.roundAt_toReal_eq _ hg

/-! ## The log-softmax pullback of `-e_t` -/

/-- For every IEEE format and every length: if the log-probabilities `y` are finite and
nonpositive, `t` is the pivot the pullback chooses and `y t < 0`, then with upstream `-e_t` the
pullback is finite and negative at `t` and finite and nonnegative elsewhere. -/
theorem pullback_sign_of_pivot [Storage Value] {n : Nat}
    (y : Tensor Value [n + 1]) (t : Fin (n + 1)) (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (y.getScalar i) = true)
    (hnonpos : ∀ i, ExecFloat.Binary.toReal (y.getScalar i) ≤ 0)
    (hpivot : Softmax.pivot y = t)
    (htarget : ExecFloat.Binary.toReal (y.getScalar t) < 0) :
    let gradient := LogSoftmax.vecBackward y
      (Tensor.map (fun x => -x) (Tensor.ofFn fun i => if i = t then 1 else 0))
    (ExecFloat.Binary.isFinite (gradient.getScalar t) = true ∧
        ExecFloat.Binary.toReal (gradient.getScalar t) < 0) ∧
      ∀ i, i ≠ t → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
        0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i) := by
  roundoff

/-- For every IEEE format and every length: if the log-probabilities `y` are finite and
nonpositive, `t` is not the pivot the pullback chooses and the computed `exp y_t` is below one,
then with upstream `-e_t` the pullback is finite and negative at `t` and finite and nonnegative
elsewhere. -/
theorem pullback_sign_of_exp_lt_one [Storage Value] {n : Nat}
    (y : Tensor Value [n + 1]) (t : Fin (n + 1)) (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (y.getScalar i) = true)
    (hnonpos : ∀ i, ExecFloat.Binary.toReal (y.getScalar i) ≤ 0)
    (hpivot : Softmax.pivot y ≠ t)
    (hexp : ExecFloat.Binary.toReal
      (MathFunctions.exp (self := Context.toMathFunctions) (y.getScalar t)) < 1) :
    let gradient := LogSoftmax.vecBackward y
      (Tensor.map (fun x => -x) (Tensor.ofFn fun i => if i = t then 1 else 0))
    (ExecFloat.Binary.isFinite (gradient.getScalar t) = true ∧
        ExecFloat.Binary.toReal (gradient.getScalar t) < 0) ∧
      ∀ i, i ≠ t → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
        0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i) := by
  roundoff

/-! ## The cross-entropy gradient -/

/-- The summed cross-entropy gradient of a one-hot target `t`, for finite logits with two or more
classes in an IEEE format: if the forward computation is finite, `t` is the pivot of the pullback
or the pullback's computed `exp` at `t` is below one, and, whenever the computed tail is zero, the
computed exponential `others` of the log-sum-exp of the other classes is finite and positive and
every entry `(logits i - logits pivot) - log1p others` of the two-level result is finite, the
gradient is finite and negative at `t` and finite and nonnegative elsewhere. -/
theorem gradient_sign [Storage Value] {n : Nat}
    (logits : Tensor Value [n + 1]) (t : Fin (n + 1)) (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (logits.getScalar i) = true) (hn : n ≠ 0) :
    let pivot : Fin (n + 1) := Softmax.pivot logits
    let runner := LogSoftmax.runnerUp logits pivot
    let shift := logits - Tensor.full _ (logits.getScalar pivot)
    let tail : Tensor Value [n + 1] := Tensor.ofFn fun j => if j = pivot then 0
      else MathFunctions.exp (shift.getScalar j)
    let inner : Tensor Value [n + 1] := Tensor.ofFn fun j =>
      if j = pivot ∨ j = runner then 0
      else MathFunctions.exp (logits.getScalar j - logits.getScalar runner)
    let others := MathFunctions.exp (shift.getScalar runner + LogSoftmax.log1pSum inner)
    let twoLevel := shift - Tensor.full _ (Context.log1p others)
    let logp := Tensor.logSoftmax logits ⟨0, Nat.one_pos⟩ .twoLevel
    let gradient := Tensor.crossEntropyBackwardInput .logits logits
      (Tensor.ofFn fun i => if i = t then 1 else 0) ⟨0, by exact Nat.zero_lt_succ _⟩ .sum
    (∀ i, ExecFloat.Binary.isFinite (shift.getScalar i) = true) →
      ExecFloat.Binary.isFinite (Tensor.sum tail) = true →
      (∀ i, ExecFloat.Binary.isFinite (logp.getScalar i) = true) →
      (Softmax.pivot logp = t ∨ ExecFloat.Binary.toReal
        (MathFunctions.exp (self := Context.toMathFunctions) (logp.getScalar t)) < 1) →
      ((Tensor.sum tail == 0) = true →
        ExecFloat.Binary.isFinite others = true ∧ 0 < ExecFloat.Binary.toReal others ∧
          ∀ i, ExecFloat.Binary.isFinite (twoLevel.getScalar i) = true) →
      (ExecFloat.Binary.isFinite (gradient.getScalar t) = true ∧
          ExecFloat.Binary.toReal (gradient.getScalar t) < 0) ∧
        ∀ i, i ≠ t → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
          0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i) := by
  intro pivot runner shift tail inner others twoLevel logp gradient hshift hsum hlogp hbackward
    htwo
  have hneg (i : Fin (n + 1)) :=
    Roundoff.CrossEntropy.twoLevelVec_neg logits hformat hfinite i hn (hshift i) hsum
      (hlogp i) htwo
  by_cases hpivot : Softmax.pivot logp = t
  · exact pullback_sign_of_pivot logp t hformat hlogp (fun i => (hneg i).le) hpivot (hneg t)
  · exact pullback_sign_of_exp_lt_one logp t hformat hlogp (fun i => (hneg i).le) hpivot
      (hbackward.resolve_left hpivot)

/-! ## Mean reduction -/

/-- The mean cross-entropy gradient of a one-hot target `t` that is the pivot of the pullback,
under the other conditions of `gradient_sign`: the division by a single class slice is exact, so
the gradient is again finite and negative at `t` and finite and nonnegative elsewhere. -/
theorem mean_sign_of_pivot [Storage Value] {n : Nat}
    (logits : Tensor Value [n + 1]) (t : Fin (n + 1)) (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (logits.getScalar i) = true) (hn : n ≠ 0) :
    let pivot : Fin (n + 1) := Softmax.pivot logits
    let runner := LogSoftmax.runnerUp logits pivot
    let shift := logits - Tensor.full _ (logits.getScalar pivot)
    let tail : Tensor Value [n + 1] := Tensor.ofFn fun j => if j = pivot then 0
      else MathFunctions.exp (shift.getScalar j)
    let inner : Tensor Value [n + 1] := Tensor.ofFn fun j =>
      if j = pivot ∨ j = runner then 0
      else MathFunctions.exp (logits.getScalar j - logits.getScalar runner)
    let others := MathFunctions.exp (shift.getScalar runner + LogSoftmax.log1pSum inner)
    let twoLevel := shift - Tensor.full _ (Context.log1p others)
    let logp := Tensor.logSoftmax logits ⟨0, Nat.one_pos⟩ .twoLevel
    let gradient := Tensor.crossEntropyBackwardInput .logits logits
      (Tensor.ofFn fun i => if i = t then 1 else 0) ⟨0, by exact Nat.zero_lt_succ _⟩
    (∀ i, ExecFloat.Binary.isFinite (shift.getScalar i) = true) →
      ExecFloat.Binary.isFinite (Tensor.sum tail) = true →
      (∀ i, ExecFloat.Binary.isFinite (logp.getScalar i) = true) →
      Softmax.pivot logp = t →
      ((Tensor.sum tail == 0) = true →
        ExecFloat.Binary.isFinite others = true ∧ 0 < ExecFloat.Binary.toReal others ∧
          ∀ i, ExecFloat.Binary.isFinite (twoLevel.getScalar i) = true) →
      (ExecFloat.Binary.isFinite (gradient.getScalar t) = true ∧
          ExecFloat.Binary.toReal (gradient.getScalar t) < 0) ∧
        ∀ i, i ≠ t → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
          0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i) := by
  intro pivot runner shift tail inner others twoLevel logp gradient hshift hsum hlogp hbackward
    htwo
  obtain ⟨⟨hfiniteTarget, htarget⟩, hothers⟩ := gradient_sign logits t hformat hfinite hn hshift
    hsum hlogp (.inl hbackward) htwo
  have hentry (i : Fin (n + 1)) : gradient.getScalar i =
      Algebraic.divNat ((Tensor.crossEntropyBackwardInput .logits logits
        (Tensor.ofFn fun i => if i = t then 1 else 0)
        ⟨0, by exact Nat.zero_lt_succ _⟩ .sum).getScalar i)
        (Tensor.axisMeanDenominator [n + 1] ⟨0, Shape.AxisInBounds.proof⟩) := by
    simp only [gradient, Tensor.crossEntropyBackwardInput, Tensor.getScalar_map]
  have hcount : Tensor.axisMeanDenominator [n + 1] ⟨0, Shape.AxisInBounds.proof⟩ = 1 := rfl
  refine ⟨?_, fun i hi => ?_⟩
  · obtain ⟨hvalue, hreal⟩ := divNat_one_of_isFinite hformat hfiniteTarget
    rw [hentry, hcount]
    exact ⟨hvalue, hreal ▸ htarget⟩
  · obtain ⟨hfiniteOther, hother⟩ := hothers i hi
    obtain ⟨hvalue, hreal⟩ := divNat_one_of_isFinite hformat hfiniteOther
    rw [hentry, hcount]
    exact ⟨hvalue, hreal ▸ hother⟩

/-- Dividing a vector that is finite and negative at `t` and finite and nonnegative elsewhere
entrywise by a count `1 ≤ m` gives a vector that is finite and nonpositive at `t` and finite and
nonnegative elsewhere. It is negative at `t` when `η < |g_t| / m`. -/
theorem divNat_sign [Storage Value] {n : Nat} (gradient : Tensor Value [n]) (t : Fin n) {m : ℕ}
    (hformat : format.isIEEE = true) (hm : 1 ≤ m)
    (hgradient : (ExecFloat.Binary.isFinite (gradient.getScalar t) = true ∧
        ExecFloat.Binary.toReal (gradient.getScalar t) < 0) ∧
      ∀ i, i ≠ t → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
        0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i)) :
    ((ExecFloat.Binary.isFinite ((Tensor.map (Algebraic.divNat · m) gradient).getScalar t) = true ∧
        ExecFloat.Binary.toReal ((Tensor.map (Algebraic.divNat · m) gradient).getScalar t) ≤ 0) ∧
      ∀ i, i ≠ t →
        ExecFloat.Binary.isFinite ((Tensor.map (Algebraic.divNat · m) gradient).getScalar i) =
            true ∧
          0 ≤ ExecFloat.Binary.toReal ((Tensor.map (Algebraic.divNat · m) gradient).getScalar i)) ∧
      (Model.underflowErrorAt format < |ExecFloat.Binary.toReal (gradient.getScalar t)| / m →
        ExecFloat.Binary.toReal ((Tensor.map (Algebraic.divNat · m) gradient).getScalar t) <
          0) := by
  obtain ⟨⟨hfiniteTarget, htarget⟩, hothers⟩ := hgradient
  have hpos : (0 : ℝ) < m := by exact_mod_cast hm
  simp only [Tensor.getScalar_map]
  refine ⟨⟨⟨isFinite_divNat hformat hpos.ne' hfiniteTarget, ?_⟩, fun i hi => ?_⟩, fun hlarge => ?_⟩
  · rw [toReal_divNat hformat hpos.ne' hfiniteTarget]
    exact Model.roundAt_nonpos format (div_nonpos_of_nonpos_of_nonneg htarget.le hpos.le)
  · obtain ⟨hfiniteOther, hother⟩ := hothers i hi
    refine ⟨isFinite_divNat hformat hpos.ne' hfiniteOther, ?_⟩
    rw [toReal_divNat hformat hpos.ne' hfiniteOther]
    exact Model.roundAt_nonneg format (div_nonneg hother hpos.le)
  · rw [toReal_divNat hformat hpos.ne' hfiniteTarget]
    refine Model.roundAt_lt_zero format ?_
    rw [abs_of_neg htarget, neg_div] at hlarge
    linarith

/-- Row `b` of the mean cross-entropy gradient of a batch with one-hot labels, under the
conditions of `gradient_sign` on the row: it is finite and nonpositive at the label and finite and
nonnegative elsewhere. For the slice count `m` it is negative at the label when `η < |g| / m`, for
the row's summed gradient `g` at the label. -/
theorem batch_sign [Storage Value] {batch n : Nat}
    (logits : Tensor Value [batch, n + 1]) (labels : Fin batch → Fin (n + 1)) (b : Fin batch)
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite ((Tensor.unstack logits b).getScalar i) = true)
    (hn : n ≠ 0) :
    let row := Tensor.unstack logits b
    let pivot : Fin (n + 1) := Softmax.pivot row
    let runner := LogSoftmax.runnerUp row pivot
    let shift := row - Tensor.full _ (row.getScalar pivot)
    let tail : Tensor Value [n + 1] := Tensor.ofFn fun j => if j = pivot then 0
      else MathFunctions.exp (shift.getScalar j)
    let inner : Tensor Value [n + 1] := Tensor.ofFn fun j =>
      if j = pivot ∨ j = runner then 0
      else MathFunctions.exp (row.getScalar j - row.getScalar runner)
    let others := MathFunctions.exp (shift.getScalar runner + LogSoftmax.log1pSum inner)
    let twoLevel := shift - Tensor.full _ (Context.log1p others)
    let logp := Tensor.logSoftmax row ⟨0, Nat.one_pos⟩ .twoLevel
    let summed := Tensor.crossEntropyBackwardInput .logits row
      (Tensor.ofFn fun i => if i = labels b then 1 else 0) ⟨0, by exact Nat.zero_lt_succ _⟩ .sum
    let gradient := Tensor.crossEntropyBackwardInput .logits logits
      (Tensor.stackLeading fun b => Tensor.ofFn fun i => if i = labels b then 1 else 0)
      ⟨1, by exact Nat.one_lt_succ_succ _⟩
    (∀ i, ExecFloat.Binary.isFinite (shift.getScalar i) = true) →
      ExecFloat.Binary.isFinite (Tensor.sum tail) = true →
      (∀ i, ExecFloat.Binary.isFinite (logp.getScalar i) = true) →
      (Softmax.pivot logp = labels b ∨ ExecFloat.Binary.toReal
        (MathFunctions.exp (self := Context.toMathFunctions) (logp.getScalar (labels b))) < 1) →
      ((Tensor.sum tail == 0) = true →
        ExecFloat.Binary.isFinite others = true ∧ 0 < ExecFloat.Binary.toReal others ∧
          ∀ i, ExecFloat.Binary.isFinite (twoLevel.getScalar i) = true) →
      ((ExecFloat.Binary.isFinite ((Tensor.unstack gradient b).getScalar (labels b)) = true ∧
          ExecFloat.Binary.toReal ((Tensor.unstack gradient b).getScalar (labels b)) ≤ 0) ∧
          ∀ i, i ≠ labels b →
            ExecFloat.Binary.isFinite ((Tensor.unstack gradient b).getScalar i) = true ∧
              0 ≤ ExecFloat.Binary.toReal ((Tensor.unstack gradient b).getScalar i)) ∧
        (Model.underflowErrorAt format < |ExecFloat.Binary.toReal (summed.getScalar (labels b))| /
            Tensor.axisMeanDenominator [batch, n + 1] ⟨1, Shape.AxisInBounds.proof⟩ →
          ExecFloat.Binary.toReal ((Tensor.unstack gradient b).getScalar (labels b)) < 0) := by
  intro row pivot runner shift tail inner others twoLevel logp summed gradient hshift hsum hlogp
    hbackward htwo
  have hsign := divNat_sign summed (labels b)
    (m := Tensor.axisMeanDenominator [batch, n + 1] ⟨1, Shape.AxisInBounds.proof⟩) hformat
    (Tensor.axisMeanDenominator_pos _ _)
    (gradient_sign row (labels b) hformat hfinite hn hshift hsum hlogp hbackward htwo)
  simp only [gradient, unstack_crossEntropyBackwardInput, Tensor.unstack_stackLeading]
  exact hsign

end General

/-! ## Instances

At the logits `[9, -9, -9]` of Barron, Gnanapragasam and Tschannen, with target `0`, the
conditions of `mean_sign_of_pivot` hold in binary32, bfloat16 and binary16, and those of
`batch_sign` hold for two such rows in bfloat16. The kernel decides them. In binary32 and
bfloat16 the computed tail is positive and the one-level branch is taken. In binary16 both
computed exponentials `exp (-18)` of the tail are zero, the two-level branch is taken, and the
computed exponential of the log-sum-exp of the other classes is `2⁻²⁴`. -/


/-- The binary32 mean cross-entropy gradient at `[9, -9, -9]` is finite and negative at the
target `0` and finite and nonnegative elsewhere. -/
theorem gradient_sign_binary32 :
    let gradient := Tensor.crossEntropyBackwardInput .logits (SoftmaxCollapse.logits (9 : Binary32))
      SoftmaxCrossEntropy.target ⟨0, by exact Nat.zero_lt_succ _⟩
    (ExecFloat.Binary.isFinite (gradient.getScalar 0) = true ∧
        ExecFloat.Binary.toReal (gradient.getScalar 0) < 0) ∧
      ∀ i, i ≠ 0 → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
        0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i) :=
  mean_sign_of_pivot _ 0 (by decide) (by decide +kernel) (by decide) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (fun h => absurd h (by decide +kernel))

/-- The bfloat16 mean cross-entropy gradient at `[9, -9, -9]` is finite and negative at the
target `0` and finite and nonnegative elsewhere. -/
theorem gradient_sign_bfloat16 :
    let gradient := Tensor.crossEntropyBackwardInput .logits (SoftmaxCollapse.logits (9 : BFloat16))
      SoftmaxCrossEntropy.target ⟨0, by exact Nat.zero_lt_succ _⟩
    (ExecFloat.Binary.isFinite (gradient.getScalar 0) = true ∧
        ExecFloat.Binary.toReal (gradient.getScalar 0) < 0) ∧
      ∀ i, i ≠ 0 → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
        0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i) :=
  mean_sign_of_pivot _ 0 (by decide) (by decide +kernel) (by decide) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (fun h => absurd h (by decide +kernel))

/-- The binary16 mean cross-entropy gradient at `[9, -9, -9]` is finite and negative at the
target `0` and finite and nonnegative elsewhere. The computed tail is zero there, and the
two-level branch is taken. -/
theorem gradient_sign_binary16 :
    let gradient := Tensor.crossEntropyBackwardInput .logits (SoftmaxCollapse.logits (9 : Binary16))
      SoftmaxCrossEntropy.target ⟨0, by exact Nat.zero_lt_succ _⟩
    (ExecFloat.Binary.isFinite (gradient.getScalar 0) = true ∧
        ExecFloat.Binary.toReal (gradient.getScalar 0) < 0) ∧
      ∀ i, i ≠ 0 → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
        0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i) :=
  mean_sign_of_pivot _ 0 (by decide) (by decide +kernel) (by decide) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (fun _ => ⟨by decide +kernel, by
      rw [ExecFloat.Binary.toReal_of_toRat?_eq_some (q := 1 / 2 ^ 24) (by decide +kernel)]
      norm_num, by decide +kernel⟩)

/-- In binary16 the target entry of the mean cross-entropy gradient at `[9, -9, -9]` decodes to
`-2⁻²⁴`. The log-softmax VJP of the negated one-hot target at the one-level log-softmax
`Tensor.logSoftmax`, whose computed tail is zero there, decodes to zero. -/
theorem binary16_toRat? :
    ExecFloat.Binary.toRat? ((Tensor.crossEntropyBackwardInput .logits
        (SoftmaxCollapse.logits (9 : Binary16)) SoftmaxCrossEntropy.target
        ⟨0, by exact Nat.zero_lt_succ _⟩).getScalar 0) = some (-1 / 2 ^ 24) ∧
      ExecFloat.Binary.toRat? ((Tensor.logSoftmaxBackward
        (Tensor.logSoftmax (SoftmaxCollapse.logits (9 : Binary16)) ⟨0, Nat.one_pos⟩)
        (Tensor.map (fun x => -x) SoftmaxCrossEntropy.target) ⟨0, Nat.one_pos⟩).getScalar 0) =
        some 0 := by
  decide +kernel

/-- In the IEEE format with exponent width 3 and fraction width 5, whose largest finite value is
`15.75`, at the logits `[0, -6, …, -6]` of 18 classes the computed tail is zero and the computed
sum of the sixteen exponentials `exp 0` of the other classes overflows. `LogSoftmax.log1pSum`
takes its `log1p` from the halved exponentials, so the log-probability of class `0` decodes to
`-5/128`, while the one-level `LogSoftmax.vec` gives zero. The exact value is about `-0.0413`. -/
example :
    let logits : Tensor (ExecFloat.Binary 3 5) [18] := Tensor.ofFn fun i => if i = 0 then 0 else -6
    ExecFloat.Binary.toRat?
        ((LogSoftmax.twoLevelVec logits).getScalar 0) = some (-5 / 128) ∧
      ExecFloat.Binary.toRat? ((LogSoftmax.vec logits).getScalar 0) = some 0 := by
  decide +kernel

/-- `gradient_sign` for bfloat16 logits over a vocabulary of 50257 classes, where the length times
the unit roundoff is about 196. -/
theorem gradient_sign_vocabulary (logits : Tensor BFloat16 [50257])
    (t : Fin 50257) (hfinite : ∀ i, ExecFloat.Binary.isFinite (logits.getScalar i) = true) :
    let pivot : Fin 50257 := Softmax.pivot logits
    let runner := LogSoftmax.runnerUp logits pivot
    let shift := logits - Tensor.full _ (logits.getScalar pivot)
    let tail : Tensor BFloat16 [50257] := Tensor.ofFn fun j => if j = pivot then 0
      else MathFunctions.exp (shift.getScalar j)
    let inner : Tensor BFloat16 [50257] := Tensor.ofFn fun j =>
      if j = pivot ∨ j = runner then 0
      else MathFunctions.exp (logits.getScalar j - logits.getScalar runner)
    let others := MathFunctions.exp (shift.getScalar runner + LogSoftmax.log1pSum inner)
    let twoLevel := shift - Tensor.full _ (Context.log1p others)
    let logp := Tensor.logSoftmax logits ⟨0, Nat.one_pos⟩ .twoLevel
    let gradient := Tensor.crossEntropyBackwardInput .logits logits
      (Tensor.ofFn fun i => if i = t then 1 else 0) ⟨0, by exact Nat.zero_lt_succ _⟩ .sum
    (∀ i, ExecFloat.Binary.isFinite (shift.getScalar i) = true) →
      ExecFloat.Binary.isFinite (Tensor.sum tail) = true →
      (∀ i, ExecFloat.Binary.isFinite (logp.getScalar i) = true) →
      (Softmax.pivot logp = t ∨ ExecFloat.Binary.toReal
        (MathFunctions.exp (self := Context.toMathFunctions) (logp.getScalar t)) < 1) →
      ((Tensor.sum tail == 0) = true →
        ExecFloat.Binary.isFinite others = true ∧ 0 < ExecFloat.Binary.toReal others ∧
          ∀ i, ExecFloat.Binary.isFinite (twoLevel.getScalar i) = true) →
      (ExecFloat.Binary.isFinite (gradient.getScalar t) = true ∧
          ExecFloat.Binary.toReal (gradient.getScalar t) < 0) ∧
        ∀ i, i ≠ t → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
          0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i) :=
  gradient_sign logits t (by decide) hfinite (by decide)

/-- Row `0` of the bfloat16 mean cross-entropy gradient of two rows `[9, -9, -9]` with labels `0`
is finite and negative at the label and finite and nonnegative elsewhere. Each entry is divided by
the slice count `2`. -/
theorem batch_sign_bfloat16 :
    let gradient := Tensor.unstack (Tensor.crossEntropyBackwardInput .logits
      (Tensor.stackLeading fun _ => SoftmaxCollapse.logits (9 : BFloat16) : Tensor BFloat16 [2, 3])
      (Tensor.stackLeading fun _ => Tensor.ofFn fun i => if i = 0 then 1 else 0)
      ⟨1, by exact Nat.one_lt_succ_succ _⟩) 0
    (ExecFloat.Binary.isFinite (gradient.getScalar 0) = true ∧
        ExecFloat.Binary.toReal (gradient.getScalar 0) < 0) ∧
      ∀ i, i ≠ 0 → ExecFloat.Binary.isFinite (gradient.getScalar i) = true ∧
        0 ≤ ExecFloat.Binary.toReal (gradient.getScalar i) := by
  obtain ⟨⟨⟨hfinite, -⟩, hothers⟩, hstrict⟩ := batch_sign
    (Tensor.stackLeading fun _ => SoftmaxCollapse.logits 9 : Tensor BFloat16 [2, 3]) (fun _ => 0) 0
    (by decide) (by decide +kernel) (by decide) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (.inl (by decide +kernel)) (fun h => absurd h (by decide +kernel))
  refine ⟨⟨hfinite, hstrict ?_⟩, hothers⟩
  have hcount : Tensor.axisMeanDenominator [2, 3] ⟨1, Shape.AxisInBounds.proof⟩ = 2 := rfl
  rw [hcount, ExecFloat.Binary.toReal_of_toRat?_eq_some (q := -131 / 2 ^ 32) (by decide +kernel)]
  refine (Model.underflowErrorAt_le_zpow _ (e := -100) (by decide)).trans_lt ?_
  norm_num

/-! ## The standard formulas -/

/-- The standard formulas give the binary32 target gradient at `[9, -9, -9]` a finite value that
is not negative: it decodes to zero. -/
theorem standard_not_neg_binary32 :
    ExecFloat.Binary.isFinite (SoftmaxCollapse.standardGradient (9 : Binary32)) = true ∧
      ¬ ExecFloat.Binary.toReal (SoftmaxCollapse.standardGradient (9 : Binary32)) < 0 := by
  have hzero := SoftmaxCollapse.binary32_standard_toRat?.2.2
  refine ⟨Model.Algebraic.isFinite_of_toRat?_eq_some hzero, ?_⟩
  rw [ExecFloat.Binary.toReal_of_toRat?_eq_some hzero]
  simp

end SoftmaxSign

end TorchLeanExamples.DeepDives.Floats.RoundingBugs
