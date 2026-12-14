/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Activation
public import TorchLean.Verify.CROWN.BoundOps.Lawful
public import TorchLean.Tensor.Context.Real

/-!
# Scalar ReLU Upper Bound

The CROWN upper relaxation `relaxUpperScalar l u` lies above ReLU on the whole interval `[l, u]`
(`relaxUpperScalar_sound`). The graph and phase-aware certificate proofs use this scalar inequality.
At a lawful scalar, the line `chordUpper l u s` of any slope `s` lies above ReLU on the real
interval `[l, u]` (`chordUpper_sound`): the backward ReLU rule of `CROWN.Op` and the rounded chord
of the exact query checker use it.
-/

@[expose] public section

namespace TorchLean.CROWN

/-- For `x` in `[l, u]`, ReLU at `x` is at most the CROWN upper line `relaxUpperScalar l u` at `x`.
-/
theorem ReLU.relaxUpperScalar_sound
    (l u x : ℝ) (hlx : l ≤ x) (hxu : x ≤ u) :
    let rp := CROWN.ReLU.relaxUpperScalar (α := ℝ) l u
    Activation.relu (α := ℝ) x ≤ rp.slope * x + rp.bias := by
  unfold CROWN.ReLU.relaxUpperScalar
  by_cases hu : u > 0
  · by_cases hlpos : l > 0
    · have hxpos : 0 < x := lt_of_lt_of_le hlpos hlx
      have hxnonneg : 0 ≤ x := le_of_lt hxpos
      simp [hu, hlpos, Activation.relu_eq_max, max_eq_left hxnonneg]
    · have hle0 : l ≤ 0 := le_of_not_gt hlpos
      have hden : 0 < (u - l) := by linarith
      simp only [hu, hlpos, ite_true, ite_false]
      by_cases hxpos : 0 < x
      · have hxnonneg : 0 ≤ x := le_of_lt hxpos
        simp [Activation.relu_eq_max, max_eq_left hxnonneg]
        -- Triangular relaxation: after clearing `u - l > 0` the claim is `l * (u - x) ≤ 0`.
        have hx_to_goal : x ≤ u / (u - l) * (x - l) := by
          rw [div_mul_eq_mul_div, le_div_iff₀ hden]
          linarith [mul_nonpos_of_nonpos_of_nonneg hle0 (sub_nonneg.mpr hxu)]
        have h2 : u / (u - l) * (x - l) = u / (u - l) * x + -(u / (u - l)) * l := by ring
        simpa [h2] using hx_to_goal
      · have hxle : x ≤ 0 := le_of_not_gt hxpos
        have h1 : u / (u - l) * x + -(u / (u - l) * l) = u / (u - l) * (x - l) := by ring
        have : 0 ≤ u / (u - l) * (x - l) := by
          apply mul_nonneg
          · have : 0 ≤ u := le_of_lt hu
            exact div_nonneg this (le_of_lt hden)
          · linarith
        simpa [Activation.relu_eq_max, max_eq_right hxle, h1] using this
  · have hxle : x ≤ 0 := le_trans hxu (le_of_not_gt hu)
    simp [hu, Activation.relu_eq_max, max_eq_right hxle]

section Lawful
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- For `x` in the real interval `[value l, value u]` and any slope `s`, `max x 0` is at most the
line `ReLU.chordUpper l u s` at `x`. -/
theorem ReLU.chordUpper_sound (l u s : α) {x : ℝ} (hl : value l ≤ x) (hu : x ≤ value u) :
    max x 0 ≤ value (ReLU.chordUpper l u s).slope * x + value (ReLU.chordUpper l u s).bias := by
  set S := value (ReLU.chordUpper l u s).slope
  set T := value (ReLU.chordUpper l u s).bias
  have hS : S = value s := rfl
  -- The line is on or above ReLU at both ends.
  have hend : ∀ e : α, (value e = value l ∨ value e = value u) →
      max (value e) 0 - S * value e ≤ T := by
    intro e he
    have hT : T = max (value (BoundOps.subUp (max l 0) (BoundOps.mulDown s l)))
        (value (BoundOps.subUp (max u 0) (BoundOps.mulDown s u))) :=
      LawfulBoundOps.toReal_max _ _
    have hl' := LawfulBoundOps.le_subUp (max l 0) (BoundOps.mulDown s l)
    have hu' := LawfulBoundOps.le_subUp (max u 0) (BoundOps.mulDown s u)
    rw [LawfulBoundOps.toReal_max, LawfulBoundOps.toReal_zero] at hl' hu'
    have hml := LawfulBoundOps.mulDown_le s l
    have hmu := LawfulBoundOps.mulDown_le s u
    rcases he with he | he <;> rw [he, hS] <;> rw [hT]
    · exact le_max_of_le_left (by linarith)
    · exact le_max_of_le_right (by linarith)
  have h1 := hend l (Or.inl rfl)
  have h2 := hend u (Or.inr rfl)
  rcases eq_or_lt_of_le (hl.trans hu) with heq | hlt
  · have hx : x = value l := by linarith
    rw [hx]
    linarith
  · have hpos : 0 < value u - value l := sub_pos.2 hlt
    have hl0 := le_max_left (value l) 0
    have hl1 := le_max_right (value l) 0
    have hu0 := le_max_left (value u) 0
    have hu1 := le_max_right (value u) 0
    refine max_le ?_ ?_
    · have key : (value u - value l) * (S * x + T - x) =
          (value u - x) * (S * value l + T - value l) +
            (x - value l) * (S * value u + T - value u) := by ring
      have hm : 0 ≤ (value u - value l) * (S * x + T - x) := by
        rw [key]
        exact add_nonneg (mul_nonneg (by linarith) (by linarith))
          (mul_nonneg (by linarith) (by linarith))
      linarith [nonneg_of_mul_nonneg_right hm hpos]
    · have key : (value u - value l) * (S * x + T) =
          (value u - x) * (S * value l + T) + (x - value l) * (S * value u + T) := by ring
      have hm : 0 ≤ (value u - value l) * (S * x + T) := by
        rw [key]
        exact add_nonneg (mul_nonneg (by linarith) (by linarith))
          (mul_nonneg (by linarith) (by linarith))
      exact nonneg_of_mul_nonneg_right hm hpos

end Lawful

end TorchLean.CROWN
