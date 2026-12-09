/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.Layers.Activation
import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise -- shake: keep
import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Tensor -- shake: keep

/-!
# The shift of stable softmax

`TorchLean.Softmax.vec` subtracts the entry at the pivot of the allowed coordinates
(`TorchLean.Softmax.pivot?`) before taking exponentials. That entry shifts to an exact zero when it
is finite, and the correctly rounded exponential of zero is exactly one. Every other numerator is a
nonnegative exponential or the zero of a blocked entry, so in every IEEE format the numerators sum
to at least one. As a `roundoff` order rule, `sum_shiftedExp_pos` supplies the positive total that
the normalization theorems of `TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay` require of
their weights, so they apply to the exponentials that softmax normalizes, with or without a mask.

The log-softmax theorems at the end use the same shift. With finite logits,
`TorchLean.LogSoftmax.vec` subtracts the `log1p` of the sum of the other shifted
exponentials, so a finite log-probability is negative when its shifted logit and that sum are finite
and the sum is positive.
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange TorchLean.Tensor

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- The pivot scan returns an allowed coordinate, on every carrier. -/
private theorem allowed_of_pivot?_eq_some {α : Type} [Storage α] [Context α] {n : Nat}
    (t : Tensor α [n]) (mask : Option (Tensor Bool [n])) {p : Fin n}
    (hp : Softmax.pivot? t mask = some p) : Softmax.allowed mask p = true := by
  have scan : ∀ (keys : List (Fin n)) (initial : Option (Fin n)),
      (∀ c, initial = some c → Softmax.allowed mask c = true) →
      ∀ c, keys.foldl (fun best i =>
        if Softmax.allowed mask i then
          match best with
          | none => some i
          | some current => some (if t.getScalar i > t.getScalar current then i else current)
        else best) initial = some c → Softmax.allowed mask c = true := by
    intro keys
    induction keys with
    | nil => exact fun initial h => h
    | cons i keys ih =>
        intro initial hinitial
        refine ih _ fun c hc => ?_
        by_cases hi : Softmax.allowed mask i = true
        · cases initial with
          | none =>
              simp only [hi, ↓reduceIte, Option.some.injEq] at hc
              exact hc ▸ hi
          | some current =>
              simp only [hi, ↓reduceIte, Option.some.injEq] at hc
              split_ifs at hc
              · exact hc ▸ hi
              · exact hc ▸ hinitial current rfl
        · simp only [hi, Bool.false_eq_true, ↓reduceIte] at hc
          exact hinitial c hc
  exact scan (List.finRange n) none (fun _ h => nomatch h) p hp

/-- The exponentials of a vector shifted by an allowed finite entry `t p` sum to at least one in
every IEEE format: `t p - t p` is an exact zero, whose correctly rounded exponential is exactly one,
and every other numerator is an exponential or the zero of a blocked entry. -/
theorem one_le_sum_shiftedExp [Storage Value] {n : Nat} (t : Tensor Value [n])
    (mask : Option (Tensor Bool [n])) (p : Fin n) (hformat : format.isIEEE = true)
    (hallowed : Softmax.allowed mask p = true)
    (hfinite : ExecFloat.Binary.isFinite (t.getScalar p) = true) :
    1 ≤ ∑ i, ExecFloat.Binary.toReal ((Softmax.shiftedExp t mask p).getScalar i) := by
  have entry (i : Fin n) : (Softmax.shiftedExp t mask p).getScalar i =
      if Softmax.allowed mask i then
        ExecFloat.Binary.CorrectlyRounded.exp (t.getScalar i - t.getScalar p)
      else 0 := by
    simp only [Softmax.shiftedExp, getScalar_ofFn]
    split
    · exact ExecFloat.Binary.CorrectlyRounded.mathFunctions_exp_of_isIEEE _
    · rfl
  have shift : ExecFloat.Binary.toReal (t.getScalar p - t.getScalar p) = 0 ∧
      ExecFloat.Binary.isFinite (t.getScalar p - t.getScalar p) = true := by
    have range : |ExecFloat.Binary.toReal (t.getScalar p) -
        ExecFloat.Binary.toReal (t.getScalar p)| ≤ Model.toReal (Model.posMaxFinite format) := by
      rw [sub_self, abs_zero]
      exact Model.toReal_posMaxFinite_nonneg format
    have finite := Model.isFinite_sub_of_abs_toReal_sub_le_posMaxFinite _ _ hformat hfinite
      hfinite range
    change Model.toReal (ExecFloat.Binary.toModel (t.getScalar p - t.getScalar p)) = 0 ∧
      Model.isFinite (ExecFloat.Binary.toModel (t.getScalar p - t.getScalar p)) = true
    simp only [ExecFloat.Binary.toModel_hSub]
    refine ⟨?_, finite⟩
    rw [Model.toReal_sub_eq_roundAt _ _ hformat finite]
    change Model.roundAt format (ExecFloat.Binary.toReal (t.getScalar p) -
      ExecFloat.Binary.toReal (t.getScalar p)) = 0
    rw [sub_self, Model.roundAt_zero]
  have pivot : ExecFloat.Binary.toReal ((Softmax.shiftedExp t mask p).getScalar p) = 1 := by
    rw [entry, ite_eq_left hallowed,
      ExecFloat.Binary.CorrectlyRounded.toReal_exp_eq_roundAt shift.2 (by
        rw [shift.1, Real.exp_zero]
        exact Model.Transcendentals.CorrectlyRounded.one_lt_overflowThreshold hformat),
      shift.1, Real.exp_zero, Model.roundAt_one]
  rw [← pivot]
  exact Finset.single_le_sum
    (f := fun i => ExecFloat.Binary.toReal ((Softmax.shiftedExp t mask p).getScalar i))
    (fun i _ => by
      simp only [entry]
      split
      · exact ExecFloat.Binary.CorrectlyRounded.toReal_exp_nonneg _
      · exact ExecFloat.Binary.toReal_zero.ge) (Finset.mem_univ p)

/-- The exponentials that softmax normalizes, shifted by the pivot of the allowed entries, have a
positive total in every IEEE format when the pivot entry is finite, as the normalization theorems of
`TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay` require. -/
@[roundoff_rule]
theorem sum_shiftedExp_pos [Storage Value] {n : Nat} (t : Tensor Value [n])
    (mask : Option (Tensor Bool [n])) (p : Fin n) (hformat : format.isIEEE = true)
    (hp : Softmax.pivot? t mask = some p)
    (hfinite : ExecFloat.Binary.isFinite (t.getScalar p) = true) :
    0 < ∑ i, ExecFloat.Binary.toReal ((Softmax.shiftedExp t mask p).getScalar i) :=
  one_pos.trans_le (one_le_sum_shiftedExp t mask p hformat
    (allowed_of_pivot?_eq_some t mask hp) hfinite)

/-! ## Log-softmax -/

section LogSoftmax

open FloatLib.Numerics

end LogSoftmax
end TorchLean.Roundoff

namespace TorchLean.LogSoftmax
open TorchLean.Roundoff
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Numerics
variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]
local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- With finite logits the pivot is finite, so `LogSoftmax.vec` subtracts
the `log1p` of the sum of the other shifted exponentials. -/
theorem vec_eq_of_isFinite [Storage Value] {n : Nat}
    (t : Tensor Value [n + 1]) (hfinite : ∀ i, ExecFloat.Binary.isFinite (t.getScalar i) = true) :
    LogSoftmax.vec t =
      let pivot : Fin (n + 1) := Softmax.pivot t
      let shift := t - Tensor.full _ (t.getScalar pivot)
      shift - (Tensor.full _ (Context.log1p (Tensor.sum
        (Tensor.ofFn fun j => if j = pivot then 0
          else MathFunctions.exp (shift.getScalar j))))) := by
  simp only [LogSoftmax.vec, isInf_eq_false_of_isFinite (hfinite _),
    Bool.false_eq_true, ↓reduceIte]

/-- A finite log-probability is negative when the shift of its logit is finite and the sum of the
exponentials other than the pivot's is finite and positive, for every length: the shifted logit is
nonpositive and `log1p` of a positive value is positive. A range condition on the exact shift
gives the finite shift, but a finite shift need not satisfy one. -/
theorem vec_neg_of_tail_pos [Storage Value] {n : Nat}
    (t : Tensor Value [n + 1]) (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (t.getScalar i) = true) (i : Fin (n + 1)) :
    let pivot : Fin (n + 1) := Softmax.pivot t
    let shift := t - Tensor.full _ (t.getScalar pivot)
    let tail : Tensor Value [n + 1] := Tensor.ofFn fun j => if j = pivot then 0
      else MathFunctions.exp (shift.getScalar j)
    ExecFloat.Binary.isFinite (shift.getScalar i) = true →
      ExecFloat.Binary.isFinite (Tensor.sum tail) = true →
      ExecFloat.Binary.isFinite ((LogSoftmax.vec t).getScalar i) = true →
      0 < ExecFloat.Binary.toReal (Tensor.sum tail) →
      ExecFloat.Binary.toReal ((LogSoftmax.vec t).getScalar i) < 0 := by
  rw [LogSoftmax.vec_eq_of_isFinite t hfinite]
  roundoff

end TorchLean.LogSoftmax
