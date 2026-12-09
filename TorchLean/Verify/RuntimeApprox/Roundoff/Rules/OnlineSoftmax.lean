/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.OnlineSoftmax
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native
import FloatLib.Tactic.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension

/-!
# Online softmax rules for `roundoff`

The online schedule of `Tensor.softmax` and `Tensor.scaledDotProductAttention` folds
`Softmax.onlineStep` over the blocks of the allowed keys of a fiber. The mask selects that list, so
`roundoff` does not read the fold as a loop over stored entries, and the rules here are the hand
bounds of `TorchLean.Verify.RuntimeApprox.OnlineSoftmax` for the two iterators.
`ErrorLaws.onlineWeight_mixedError` is `ErrorLaws.onlineWeight_error` for the weight of one key, and
`ErrorLaws.onlineAttend_mixedError` is `ErrorLaws.onlineAverage_error` for one query with
`round = id`, both for every scalar with the laws `ErrorLaws`, so the weights are not rounded before
their products with the values. Each writes its allowance relative to its reference and has an
absolute form whose reference writes its sums as folds over the indices, which the absolute analysis
reads as loops.

The references are the softmax weight and the softmax average of the allowed keys on the decoded
inputs. The scores are bounded by `maxFinite / 2`, and the blocks by the smaller of the block size
and the number of allowed keys, or by that number for size `0`. A blocked key, or a fiber without an
allowed key, is exactly zero, with a zero reference, zero budgets and no range premises. When the
scores are computed, as the scaled products of attention are, the analysis propagates their errors
through the reference.

Attention takes the online average of an entry where it is finite and a fallback elsewhere
(`Context.orFinite`). The average is finite under the premises of its bound, and the absolute
analysis does not derive finiteness, so `abs_toReal_orFinite_onlineAttend_sub_le` and
`abs_native_orFinite_onlineAttend_sub_le` give the entry the absolute bound of the average under
those premises alone (`ErrorLaws.abs_val_orFinite_onlineAttend_sub_le`).

The rules are their instances at the configured values of an IEEE format (`onlineWeight_mixedError`,
`abs_toReal_onlineWeight_sub_le`, `onlineAttend_mixedError`, `abs_toReal_onlineAttend_sub_le`) and,
in absolute form, at the rounded reals of every format (`abs_rounded_onlineWeight_sub_le`,
`abs_rounded_onlineAttend_sub_le`). The rounded laws hold on the grid (`ErrorLaws.rounded`), and the
rounded analysis does not keep its inputs there, so those rules state the allowed scores and values
on the grid as premises. Native `Float32` has the laws through its binary32 import
(`ErrorLaws.native`): the arithmetic of finite values imports as binary32's, and the exponential is
the host's `expf`, so the native rules (`abs_native_onlineWeight_sub_le`,
`abs_native_onlineAttend_sub_le`) take the analysis' contract of `expf` at the nonpositive
arguments, with its error bound added to the underflow allowance, and `HostExpLaw`, which says that
`expf` keeps those arguments in `[0, 1]` and takes zero to one.
-/

public section

namespace TorchLean.Softmax.Online

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics

/-- Every block of the keys has at most `min size N` of the `N` keys, or all of them when
`size = 0`. -/
private theorem length_le_of_mem_toChunks_min {β : Type} (size : Nat) (keys : List β) :
    ∀ block ∈ List.toChunks size keys,
      block.length ≤ if size = 0 then keys.length else min size keys.length := by
  intro block hblock
  have hflat : block.length ≤ keys.length := by
    rw [← TorchLean.List.flatten_toChunks size keys, List.length_flatten]
    exact List.le_sum_of_mem (List.mem_map_of_mem hblock)
  split_ifs with hsize
  · exact hflat
  · exact le_min
      (TorchLean.List.length_le_of_mem_toChunks (Nat.pos_of_ne_zero hsize) keys block hblock) hflat

/-- The block bound is at least one when there is a key. -/
private theorem one_le_blockBound {size N : Nat} (hN : 0 < N) :
    (1 : ℝ) ≤ ((if size = 0 then N else min size N : Nat) : ℝ) := by
  have : 1 ≤ if size = 0 then N else min size N := by
    split_ifs with hsize
    · exact hN
    · exact le_min (Nat.pos_of_ne_zero hsize) hN
  exact_mod_cast this

/-- `onlineWeight_error`'s bound with its allowance relative to the weight `W / S`. -/
private theorem weight_bound_eq {r a W S El Ej : ℝ} (hS : S ≠ 0) (hSE : S - El ≠ 0) :
    (1 + r) * ((W * Ej + a + W / S * El) / (S - El)) + r * (W / S) + a =
      (r + (1 + r) * ((El + S * Ej) / (S - El))) * (W / S) + (a + (1 + r) * (a / (S - El))) := by
  field_simp
  ring

/-- `onlineAverage_error`'s bound with its allowance relative to the average `A`. -/
private theorem average_bound_eq {r a A El Eo S : ℝ} :
    (1 + r) * ((Eo + A * El) / (S - El)) + r * A + a =
      (r + (1 + r) * (El / (S - El))) * A + ((1 + r) * (Eo / (S - El)) + a) := by
  ring

section General
variable {σ : Type} [Context σ] (Λ : ErrorLaws σ)

local notation "u" => Λ.u
local notation "η" => Λ.η
local notation "maxFinite" => Λ.maxFinite

namespace ErrorLaws

/-- A weight shifted by the running maximum, times its allowance, is nonnegative when the score is
at most the maximum and the exponent's constant is nonnegative. -/
private theorem allowance_nonneg {s M c : ℝ} (hs : s ≤ M) (hc : 0 ≤ c) :
    0 ≤ Real.exp (s - M) * (Real.exp (u * (M - s) + c) - 1) := by
  have hu : 0 ≤ u := (Λ.u_pos).le
  refine mul_nonneg (Real.exp_pos _).le (sub_nonneg.mpr (Real.one_le_exp ?_))
  nlinarith

/-- For every scalar with the laws `Λ` and every block size, the online softmax weight of an allowed
key `j` is finite and has the mixed error of `onlineWeight_error` against the softmax weight
`exp s_j / ∑ exp s_i` over the allowed keys. A blocked key has weight zero. Every premise applies
only when `j` is allowed: finite allowed scores of magnitude at most `maxFinite / 2` and the ranges
of `onlineWeight_error`. -/
theorem onlineWeight_mixedError (blocks : Softmax.BlockPartition) {n : Nat} (score : Fin n → σ)
    (allowed : Fin n → Bool) (j : Fin n) :
    let keys := Softmax.onlineKeys score (fun _ => 0) allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let M := keys.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val (score j))
    let S := (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let W := Real.exp (Λ.val (score j) - M)
    let El := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Ej := Real.exp (u * (M - Λ.val (score j)) + u) - 1
    (allowed j = true → ∀ i, allowed i = true → Λ.fin (score i) = true) →
    (allowed j = true → ∀ i, allowed i = true →
      2 * |Λ.val (score i)| ≤ maxFinite) →
    (allowed j = true → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (allowed j = true → El < S) → (allowed j = true → (W + (W * Ej + η)) / (S - El) ≤ maxFinite) →
    Λ.fin (Softmax.onlineWeight blocks score allowed j) = true ∧
      MixedError (Λ.val (Softmax.onlineWeight blocks score allowed j))
        (if allowed j then Real.exp (Λ.val (score j)) /
          ∑ i, (if allowed i then Real.exp (Λ.val (score i)) else 0) else 0)
        (if allowed j then u + (1 + u) * ((El + S * Ej) / (S - El)) else 0)
        (if allowed j then η + (1 + u) * (η / (S - El)) else 0) := by
  intro keys N B T M S W El Ej hfinite hscore hrangel hden hquot
  have hu : 0 ≤ u := (Λ.u_pos).le
  have hη : 0 ≤ η := (Λ.η_pos).le
  by_cases hj : allowed j = true
  · have hK : 2 * (maxFinite / 2) ≤ maxFinite := le_of_eq (by ring)
    have hscore' : ∀ i, allowed i = true → Λ.fin (score i) = true ∧
        |Λ.val (score i)| ≤ maxFinite / 2 :=
      fun i hi => ⟨hfinite hj i hi, by linarith [hscore hj i hi]⟩
    have hB : ∀ block ∈ List.toChunks blocks.size keys, block.length ≤ B :=
      length_le_of_mem_toChunks_min blocks.size keys
    obtain ⟨hfin, hbound⟩ := Λ.onlineWeight_error blocks score allowed j hj hK hscore' hB
      (hrangel hj) (hden hj) (hquot hj)
    have href : W / S = Real.exp (Λ.val (score j)) /
        ∑ i, if allowed i then Real.exp (Λ.val (score i)) else 0 :=
      Λ.onlineWeight_reference_eq score allowed j
    have hjkey : (score j, (0 : σ)) ∈ keys := by
      simp only [keys, Softmax.onlineKeys, List.mem_map, List.mem_filter,
        List.mem_finRange, true_and]
      exact ⟨j, hj, rfl⟩
    have hMle : ∀ e ∈ keys, Λ.val e.1 ≤ M := fun e he =>
      TorchLean.List.le_foldl_max_of_mem keys
          (fun e : σ × σ => Λ.val e.1) he
    have hB1 : (1 : ℝ) ≤ B :=
      one_le_blockBound (List.length_pos_iff.mpr (List.ne_nil_of_mem hjkey))
    have hEl : 0 ≤ El := by
      refine add_nonneg (List.sum_nonneg fun x hx => ?_) ?_
      · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
        exact allowance_nonneg Λ (hMle e he) (by have := Nat.cast_nonneg (α := ℝ) T; nlinarith)
      · have hg := one_le_residualGrowth hu hη
        unfold blockResidual
        positivity
    have hEj : 0 ≤ Ej := sub_nonneg.mpr (Real.one_le_exp (by nlinarith [hMle _ hjkey]))
    have hW : 0 < W := Real.exp_pos _
    have hSE : 0 < S - El := by linarith [hden hj]
    have hS : 0 < S := by linarith
    simp only [hj, ↓reduceIte]
    refine ⟨hfin, ⟨by positivity, by positivity, ?_⟩⟩
    rw [← href, abs_of_pos (div_pos hW hS)]
    exact hbound.trans (le_of_eq (weight_bound_eq hS.ne' hSE.ne'))
  · have hj' : allowed j = false := by simpa using hj
    have hzero : Softmax.onlineWeight blocks score allowed j = 0 := by
      unfold Softmax.onlineWeight
      split <;> simp [hj']
    simp only [hj', Bool.false_eq_true, ↓reduceIte, hzero]
    exact ⟨Λ.fin_zero, by
      rw [Λ.val_zero]; exact MixedError.refl 0⟩

/-- The absolute form of `onlineWeight_mixedError`, with the normalizer of the reference as a fold
over the indices, which the absolute analysis reads as a loop. -/
theorem abs_val_onlineWeight_sub_le
    (blocks : Softmax.BlockPartition) {n : Nat} (score : Fin n → σ) (allowed : Fin n → Bool)
    (j : Fin n) :
    let keys := Softmax.onlineKeys score (fun _ => 0) allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let M := keys.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val (score j))
    let S := (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let W := Real.exp (Λ.val (score j) - M)
    let El := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Ej := Real.exp (u * (M - Λ.val (score j)) + u) - 1
    let reference := if allowed j then Real.exp (Λ.val (score j)) /
        (List.finRange n).foldl (fun total i =>
          total + if allowed i then Real.exp (Λ.val (score i)) else 0) 0
      else 0
    (allowed j = true → ∀ i, allowed i = true → Λ.fin (score i) = true) →
    (allowed j = true → ∀ i, allowed i = true →
      2 * |Λ.val (score i)| ≤ maxFinite) →
    (allowed j = true → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (allowed j = true → El < S) → (allowed j = true → (W + (W * Ej + η)) / (S - El) ≤ maxFinite) →
    |Λ.val (Softmax.onlineWeight blocks score allowed j) - reference| ≤
      (if allowed j then u + (1 + u) * ((El + S * Ej) / (S - El)) else 0) * |reference| +
        (if allowed j then η + (1 + u) * (η / (S - El)) else 0) := by
  intro keys N B T M S W El Ej reference hfinite hscore hrangel hden hquot
  simp only [reference, Roundoff.foldl_finRange_add_eq_sum]
  exact (Λ.onlineWeight_mixedError blocks score allowed j hfinite hscore hrangel hden
    hquot).2.bound

/-- `onlineAttend_mixedError` for the list `keys` of the allowed keys. -/
private theorem onlineAttend_mixedError_of_keys
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → σ)
    (allowed : Fin n → Bool) (keys : List (σ × σ))
    (hkeys : Softmax.onlineKeys score value allowed = keys)
    (hfinite : ∀ i, allowed i = true → Λ.fin (score i) = true)
    (hscore : ∀ i, allowed i = true → 2 * |Λ.val (score i)| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true → Λ.fin (value i) = true) :
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |Λ.val e.2|) 0
    let M := keys.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val (keys.headD (0, 0)).1)
    let S := (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let O := (keys.map fun e =>
      Real.exp (Λ.val e.1 - M) * Λ.val e.2).sum
    let El := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        |Λ.val e.2| *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    Λ.fin (Softmax.onlineAttend blocks score value allowed) = true ∧
      MixedError
        (Λ.val (Softmax.onlineAttend blocks score value allowed))
        (if 0 < N then (∑ i, if allowed i then Real.exp (Λ.val (score i)) *
            Λ.val (value i) else 0) /
          ∑ i, (if allowed i then Real.exp (Λ.val (score i)) else 0) else 0)
        (if 0 < N then u + (1 + u) * (El / (S - El)) else 0)
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) := by
  have hu : 0 ≤ u := (Λ.u_pos).le
  have hη : 0 ≤ η := (Λ.η_pos).le
  have hmem : ∀ e ∈ keys, ∃ i, allowed i = true ∧ e = (score i, value i) := by
    intro e he
    rw [← hkeys] at he
    simp only [Softmax.onlineKeys, List.mem_map, List.mem_filter, List.mem_finRange,
      true_and] at he
    obtain ⟨i, hi, rfl⟩ := he
    exact ⟨i, hi, rfl⟩
  cases keys with
  | nil =>
    intro N B T V M S O El Eo _ _ _ _
    have hreplay : Softmax.onlineAttendReplay blocks score value allowed = 0 := by
      unfold Softmax.onlineAttendReplay
      rw [hkeys]
    have hzero : Softmax.onlineAttend blocks score value allowed = 0 := by
      rw [Softmax.onlineAttend_eq_replay blocks score value allowed (by
        rw [hreplay]
        exact Λ.context_fin Λ.fin_zero), hreplay]
    have hN : ¬0 < N := by simp [N]
    rw [hzero, Λ.val_zero]
    simp only [hN, ↓reduceIte]
    exact ⟨Λ.fin_zero, MixedError.refl 0⟩
  | cons first rest =>
    intro N B T V M S O El Eo hrangel hrangeo hden hquot
    have hpos : 0 < N := by simp [N]
    have hflat := TorchLean.List.flatten_toChunks blocks.size (first :: rest)
    have hV : 0 ≤ V := TorchLean.List.le_foldl_max_init (first :: rest)
      (fun e : σ × σ => |Λ.val e.2|) 0
    have hkeyfacts : ∀ e ∈ (List.toChunks blocks.size (first :: rest)).flatten,
        Λ.fin e.1 = true ∧ Λ.fin e.2 = true ∧
          |Λ.val e.1| ≤ maxFinite / 2 ∧ |Λ.val e.2| ≤ V := by
      intro e he
      rw [hflat] at he
      have hVe := TorchLean.List.le_foldl_max_of_mem (first :: rest)
        (fun e : σ × σ => |Λ.val e.2|) (acc := 0) he
      obtain ⟨i, hi, rfl⟩ := hmem e he
      exact ⟨hfinite i hi, hvalue i hi, by linarith [hscore i hi], hVe⟩
    have hfirst := hkeyfacts first (by rw [hflat]; exact List.mem_cons_self ..)
    have hB : ∀ block ∈ List.toChunks blocks.size (first :: rest), block.length ≤ B :=
      length_le_of_mem_toChunks_min blocks.size (first :: rest)
    have h := Λ.onlineAverage_error id (uL := 0) (ηL := 0) le_rfl le_rfl
      (fun x hx h01 => ⟨hx, h01, by simp⟩) first.1
      (List.toChunks blocks.size (first :: rest)) (K := maxFinite / 2) (V := V)
      (B := B) (le_of_eq (by ring)) hV hfirst.1 hfirst.2.2.1 hB hkeyfacts
    rw [hflat] at h
    simp only [add_zero] at h
    obtain ⟨hfin, hbound⟩ := h (hrangel hpos) (hrangeo hpos) (hden hpos) (hquot hpos)
    have hreplay : Softmax.onlineAttendReplay blocks score value allowed =
        Softmax.onlineAverage (fun x => MathFunctions.exp x) id id
          first.1 (List.toChunks blocks.size (first :: rest)) := by
      unfold Softmax.onlineAttendReplay
      rw [hkeys]
      simp only [Softmax.onlineStart_of_isInf_eq_false
        first rest (Λ.isInf_of_fin hfirst.1)]
    have hattend : Softmax.onlineAttend blocks score value allowed =
        Softmax.onlineAverage (fun x => MathFunctions.exp x) id id
          first.1 (List.toChunks blocks.size (first :: rest)) := by
      rw [Softmax.onlineAttend_eq_replay blocks score value allowed (by
        rw [hreplay]; exact Λ.context_fin hfin), hreplay]
    have hshift (x : ℝ) : Real.exp (x - M) = Real.exp x * Real.exp (-M) := by
      rw [← Real.exp_add]; ring_nf
    have href : O / S = (∑ i, if allowed i then Real.exp (Λ.val (score i)) *
          Λ.val (value i) else 0) /
        ∑ i, if allowed i then Real.exp (Λ.val (score i)) else 0 := by
      simp only [O, S, ← hkeys, Softmax.onlineKeys, List.map_map, Fin.sum_univ_def,
        List.sum_map_ite, Bool.decide_eq_true, List.sum_map_zero, add_zero]
      simp only [Function.comp_def, hshift, mul_right_comm _ (Real.exp (-M)),
        List.sum_map_mul_right]
      exact mul_div_mul_right _ _ (Real.exp_ne_zero _)
    have hMle : ∀ e ∈ first :: rest, Λ.val e.1 ≤ M := fun e he =>
      TorchLean.List.le_foldl_max_of_mem (first :: rest)
        (fun e : σ × σ => Λ.val e.1) he
    have hB1 : (1 : ℝ) ≤ B := one_le_blockBound hpos
    have hT : (0 : ℝ) ≤ T := Nat.cast_nonneg _
    have hg := one_le_residualGrowth hu hη
    have hEl : 0 ≤ El := by
      refine add_nonneg (List.sum_nonneg fun x hx => ?_) ?_
      · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
        exact allowance_nonneg Λ (hMle e he) (by nlinarith)
      · unfold blockResidual
        positivity
    have hEo : 0 ≤ Eo := by
      refine add_nonneg (List.sum_nonneg fun x hx => ?_) ?_
      · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
        have := allowance_nonneg Λ (hMle e he)
          (by nlinarith : 0 ≤ u * (B + 3 * T))
        rw [mul_right_comm]
        exact mul_nonneg this (abs_nonneg _)
      · unfold blockResidual productResidual
        positivity
    have hSE : 0 < S - El := by linarith [hden hpos]
    rw [hattend]
    simp only [hpos, ↓reduceIte]
    refine ⟨hfin, ⟨by positivity, by positivity, ?_⟩⟩
    rw [← href]
    exact hbound.trans (le_of_eq average_bound_eq)

/-- For every scalar with the laws `Λ` and every block size, online softmax attention of one query
and value coordinate is finite and has the mixed error of `onlineAverage_error` with `round = id`
against the softmax average `∑ exp s_i v_i / ∑ exp s_i` of the allowed keys. Without an allowed key
it is zero. The premises are finite allowed scores of magnitude at most `maxFinite / 2`, finite
allowed values and, when some key is allowed, the ranges of `onlineAverage_error`. -/
theorem onlineAttend_mixedError
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → σ)
    (allowed : Fin n → Bool)
    (hfinite : ∀ i, allowed i = true → Λ.fin (score i) = true)
    (hscore : ∀ i, allowed i = true → 2 * |Λ.val (score i)| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true → Λ.fin (value i) = true) :
    let keys := Softmax.onlineKeys score value allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |Λ.val e.2|) 0
    let M := keys.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val (keys.headD (0, 0)).1)
    let S := (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let O := (keys.map fun e =>
      Real.exp (Λ.val e.1 - M) * Λ.val e.2).sum
    let El := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        |Λ.val e.2| *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    Λ.fin (Softmax.onlineAttend blocks score value allowed) = true ∧
      MixedError
        (Λ.val (Softmax.onlineAttend blocks score value allowed))
        (if 0 < N then (∑ i, if allowed i then Real.exp (Λ.val (score i)) *
            Λ.val (value i) else 0) /
          ∑ i, (if allowed i then Real.exp (Λ.val (score i)) else 0) else 0)
        (if 0 < N then u + (1 + u) * (El / (S - El)) else 0)
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) :=
  onlineAttend_mixedError_of_keys Λ blocks score value allowed _ rfl hfinite hscore hvalue

/-- The absolute form of `onlineAttend_mixedError`, with the sums of the reference as folds over
the indices, which the absolute analysis reads as loops. -/
theorem abs_val_onlineAttend_sub_le
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → σ)
    (allowed : Fin n → Bool)
    (hfinite : ∀ i, allowed i = true → Λ.fin (score i) = true)
    (hscore : ∀ i, allowed i = true → 2 * |Λ.val (score i)| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true → Λ.fin (value i) = true) :
    let keys := Softmax.onlineKeys score value allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |Λ.val e.2|) 0
    let M := keys.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val (keys.headD (0, 0)).1)
    let S := (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let O := (keys.map fun e =>
      Real.exp (Λ.val e.1 - M) * Λ.val e.2).sum
    let El := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        |Λ.val e.2| *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    let reference := if 0 < N then (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp (Λ.val (score i)) *
          Λ.val (value i) else 0) 0 /
      (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp (Λ.val (score i)) else 0) 0 else 0
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    |Λ.val (Softmax.onlineAttend blocks score value allowed) -
        reference| ≤
      (if 0 < N then u + (1 + u) * (El / (S - El)) else 0) * |reference| +
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) := by
  intro keys N B T V M S O El Eo reference hrangel hrangeo hden hquot
  simp only [reference, Roundoff.foldl_finRange_add_eq_sum]
  exact (Λ.onlineAttend_mixedError blocks score value allowed hfinite hscore hvalue hrangel
    hrangeo hden hquot).2.bound

/-- `abs_val_onlineAttend_sub_le` through `Context.orFinite`: under its premises the online average
is finite, so `Context.orFinite` of it and any fallback is the average, with its bound. -/
theorem abs_val_orFinite_onlineAttend_sub_le
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → σ)
    (allowed : Fin n → Bool) (fallback : Unit → σ)
    (hfinite : ∀ i, allowed i = true → Λ.fin (score i) = true)
    (hscore : ∀ i, allowed i = true → 2 * |Λ.val (score i)| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true → Λ.fin (value i) = true) :
    let keys := Softmax.onlineKeys score value allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |Λ.val e.2|) 0
    let M := keys.foldl (fun m e => max m (Λ.val e.1))
      (Λ.val (keys.headD (0, 0)).1)
    let S := (keys.map fun e => Real.exp (Λ.val e.1 - M)).sum
    let O := (keys.map fun e =>
      Real.exp (Λ.val e.1 - M) * Λ.val e.2).sum
    let El := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (Λ.val e.1 - M) *
        |Λ.val e.2| *
        (Real.exp (u * (M - Λ.val e.1) + u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    let reference := if 0 < N then (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp (Λ.val (score i)) *
          Λ.val (value i) else 0) 0 /
      (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp (Λ.val (score i)) else 0) 0 else 0
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    |Λ.val (Context.orFinite (Softmax.onlineAttend blocks score value allowed) fallback) -
        reference| ≤
      (if 0 < N then u + (1 + u) * (El / (S - El)) else 0) * |reference| +
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) := by
  intro keys N B T V M S O El Eo reference hrangel hrangeo hden hquot
  rw [Context.orFinite_eq_self fallback (Λ.context_fin (Λ.onlineAttend_mixedError blocks score
    value allowed hfinite hscore hvalue hrangel hrangeo hden hquot).1)]
  exact Λ.abs_val_onlineAttend_sub_le blocks score value allowed hfinite hscore hvalue hrangel
    hrangeo hden hquot

end ErrorLaws

end General

section Configured
variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)
local notation "u" => Model.unitRoundoffAt format
local notation "η" => Model.underflowErrorAt format
local notation "maxFinite" => Model.toReal (Model.posMaxFinite format)

/-- In an IEEE format and for every block size, the online softmax weight of an allowed key `j` is
finite and has the mixed error of `onlineWeight_error` against the softmax weight
`exp s_j / ∑ exp s_i` over the allowed keys. A blocked key has weight zero. Every premise applies
only when `j` is allowed: finite allowed scores of magnitude at most `maxFinite / 2` and the ranges
of `onlineWeight_error`. -/
@[roundoff_rule]
theorem onlineWeight_mixedError (hformat : format.isIEEE = true)
    (blocks : Softmax.BlockPartition) {n : Nat} (score : Fin n → Value) (allowed : Fin n → Bool)
    (j : Fin n) :
    let keys := Softmax.onlineKeys score (fun _ => 0) allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let M := keys.foldl (fun m e => max m (ExecFloat.Binary.toReal e.1))
      (ExecFloat.Binary.toReal (score j))
    let S := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M)).sum
    let W := Real.exp (ExecFloat.Binary.toReal (score j) - M)
    let El := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Ej := Real.exp (u * (M - ExecFloat.Binary.toReal (score j)) + u) - 1
    (allowed j = true → ∀ i, allowed i = true → ExecFloat.Binary.isFinite (score i) = true) →
    (allowed j = true → ∀ i, allowed i = true →
      2 * |ExecFloat.Binary.toReal (score i)| ≤ maxFinite) →
    (allowed j = true → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (allowed j = true → El < S) → (allowed j = true → (W + (W * Ej + η)) / (S - El) ≤ maxFinite) →
    ExecFloat.Binary.isFinite (Softmax.onlineWeight blocks score allowed j) = true ∧
      MixedError (ExecFloat.Binary.toReal (Softmax.onlineWeight blocks score allowed j))
        (if allowed j then Real.exp (ExecFloat.Binary.toReal (score j)) /
          ∑ i, (if allowed i then Real.exp (ExecFloat.Binary.toReal (score i)) else 0) else 0)
        (if allowed j then u + (1 + u) * ((El + S * Ej) / (S - El)) else 0)
        (if allowed j then η + (1 + u) * (η / (S - El)) else 0) :=
  (ErrorLaws.configured hformat).onlineWeight_mixedError blocks score allowed j

/-- The absolute form of `onlineWeight_mixedError`, with the normalizer of the reference as a fold
over the indices, which the absolute analysis reads as a loop. -/
@[roundoff_rule]
theorem abs_toReal_onlineWeight_sub_le (hformat : format.isIEEE = true)
    (blocks : Softmax.BlockPartition) {n : Nat} (score : Fin n → Value) (allowed : Fin n → Bool)
    (j : Fin n) :
    let keys := Softmax.onlineKeys score (fun _ => 0) allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let M := keys.foldl (fun m e => max m (ExecFloat.Binary.toReal e.1))
      (ExecFloat.Binary.toReal (score j))
    let S := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M)).sum
    let W := Real.exp (ExecFloat.Binary.toReal (score j) - M)
    let El := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Ej := Real.exp (u * (M - ExecFloat.Binary.toReal (score j)) + u) - 1
    let reference := if allowed j then Real.exp (ExecFloat.Binary.toReal (score j)) /
        (List.finRange n).foldl (fun total i =>
          total + if allowed i then Real.exp (ExecFloat.Binary.toReal (score i)) else 0) 0
      else 0
    (allowed j = true → ∀ i, allowed i = true → ExecFloat.Binary.isFinite (score i) = true) →
    (allowed j = true → ∀ i, allowed i = true →
      2 * |ExecFloat.Binary.toReal (score i)| ≤ maxFinite) →
    (allowed j = true → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (allowed j = true → El < S) → (allowed j = true → (W + (W * Ej + η)) / (S - El) ≤ maxFinite) →
    |ExecFloat.Binary.toReal (Softmax.onlineWeight blocks score allowed j) - reference| ≤
      (if allowed j then u + (1 + u) * ((El + S * Ej) / (S - El)) else 0) * |reference| +
        (if allowed j then η + (1 + u) * (η / (S - El)) else 0) :=
  (ErrorLaws.configured hformat).abs_val_onlineWeight_sub_le blocks score allowed j

/-- In an IEEE format and for every block size, online softmax attention of one query and value
coordinate is finite and has the mixed error of `onlineAverage_error` with `round = id` against the
softmax average `∑ exp s_i v_i / ∑ exp s_i` of the allowed keys. Without an allowed key it is zero.
The premises are finite allowed scores of magnitude at most `maxFinite / 2`, finite allowed values
and, when some key is allowed, the ranges of `onlineAverage_error`. -/
@[roundoff_rule]
theorem onlineAttend_mixedError (hformat : format.isIEEE = true)
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → Value)
    (allowed : Fin n → Bool)
    (hfinite : ∀ i, allowed i = true → ExecFloat.Binary.isFinite (score i) = true)
    (hscore : ∀ i, allowed i = true → 2 * |ExecFloat.Binary.toReal (score i)| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true → ExecFloat.Binary.isFinite (value i) = true) :
    let keys := Softmax.onlineKeys score value allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |ExecFloat.Binary.toReal e.2|) 0
    let M := keys.foldl (fun m e => max m (ExecFloat.Binary.toReal e.1))
      (ExecFloat.Binary.toReal (keys.headD (0, 0)).1)
    let S := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M)).sum
    let O := (keys.map fun e =>
      Real.exp (ExecFloat.Binary.toReal e.1 - M) * ExecFloat.Binary.toReal e.2).sum
    let El := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        |ExecFloat.Binary.toReal e.2| *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    ExecFloat.Binary.isFinite (Softmax.onlineAttend blocks score value allowed) = true ∧
      MixedError
        (ExecFloat.Binary.toReal (Softmax.onlineAttend blocks score value allowed))
        (if 0 < N then (∑ i, if allowed i then Real.exp (ExecFloat.Binary.toReal (score i)) *
            ExecFloat.Binary.toReal (value i) else 0) /
          ∑ i, (if allowed i then Real.exp (ExecFloat.Binary.toReal (score i)) else 0) else 0)
        (if 0 < N then u + (1 + u) * (El / (S - El)) else 0)
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) :=
  (ErrorLaws.configured hformat).onlineAttend_mixedError blocks score value allowed hfinite hscore
    hvalue

/-- The absolute form of `onlineAttend_mixedError`, with the sums of the reference as folds over
the indices, which the absolute analysis reads as loops. -/
@[roundoff_rule]
theorem abs_toReal_onlineAttend_sub_le (hformat : format.isIEEE = true)
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → Value)
    (allowed : Fin n → Bool)
    (hfinite : ∀ i, allowed i = true → ExecFloat.Binary.isFinite (score i) = true)
    (hscore : ∀ i, allowed i = true → 2 * |ExecFloat.Binary.toReal (score i)| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true → ExecFloat.Binary.isFinite (value i) = true) :
    let keys := Softmax.onlineKeys score value allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |ExecFloat.Binary.toReal e.2|) 0
    let M := keys.foldl (fun m e => max m (ExecFloat.Binary.toReal e.1))
      (ExecFloat.Binary.toReal (keys.headD (0, 0)).1)
    let S := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M)).sum
    let O := (keys.map fun e =>
      Real.exp (ExecFloat.Binary.toReal e.1 - M) * ExecFloat.Binary.toReal e.2).sum
    let El := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        |ExecFloat.Binary.toReal e.2| *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    let reference := if 0 < N then (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp (ExecFloat.Binary.toReal (score i)) *
          ExecFloat.Binary.toReal (value i) else 0) 0 /
      (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp (ExecFloat.Binary.toReal (score i)) else 0) 0 else 0
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    |ExecFloat.Binary.toReal (Softmax.onlineAttend blocks score value allowed) -
        reference| ≤
      (if 0 < N then u + (1 + u) * (El / (S - El)) else 0) * |reference| +
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) :=
  (ErrorLaws.configured hformat).abs_val_onlineAttend_sub_le blocks score value allowed hfinite
    hscore hvalue

/-- `abs_toReal_onlineAttend_sub_le` through `Context.orFinite`, the form in which attention reads
the online average. -/
@[roundoff_rule]
theorem abs_toReal_orFinite_onlineAttend_sub_le (hformat : format.isIEEE = true)
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → Value)
    (allowed : Fin n → Bool) (fallback : Unit → Value)
    (hfinite : ∀ i, allowed i = true → ExecFloat.Binary.isFinite (score i) = true)
    (hscore : ∀ i, allowed i = true → 2 * |ExecFloat.Binary.toReal (score i)| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true → ExecFloat.Binary.isFinite (value i) = true) :
    let keys := Softmax.onlineKeys score value allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |ExecFloat.Binary.toReal e.2|) 0
    let M := keys.foldl (fun m e => max m (ExecFloat.Binary.toReal e.1))
      (ExecFloat.Binary.toReal (keys.headD (0, 0)).1)
    let S := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M)).sum
    let O := (keys.map fun e =>
      Real.exp (ExecFloat.Binary.toReal e.1 - M) * ExecFloat.Binary.toReal e.2).sum
    let El := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal e.1 - M) *
        |ExecFloat.Binary.toReal e.2| *
        (Real.exp (u * (M - ExecFloat.Binary.toReal e.1) + u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    let reference := if 0 < N then (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp (ExecFloat.Binary.toReal (score i)) *
          ExecFloat.Binary.toReal (value i) else 0) 0 /
      (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp (ExecFloat.Binary.toReal (score i)) else 0) 0 else 0
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    |ExecFloat.Binary.toReal
          (Context.orFinite (Softmax.onlineAttend blocks score value allowed) fallback) -
        reference| ≤
      (if 0 < N then u + (1 + u) * (El / (S - El)) else 0) * |reference| +
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) :=
  (ErrorLaws.configured hformat).abs_val_orFinite_onlineAttend_sub_le blocks score value allowed
    fallback hfinite hscore hvalue

end Configured

section Rounded
variable {format : FloatFormat}

local notation "u" => Model.unitRoundoffAt format
local notation "η" => Model.underflowErrorAt format
local notation "maxFinite" => Model.toReal (Model.posMaxFinite format)

/-- `abs_toReal_onlineWeight_sub_le` at the rounded reals of a format, for scores on its grid. -/
@[roundoff_rule]
theorem abs_rounded_onlineWeight_sub_le
    (blocks : Softmax.BlockPartition) {n : Nat} (score : Fin n → Rounded format)
    (allowed : Fin n → Bool) (j : Fin n) :
    let keys := Softmax.onlineKeys score (fun _ => 0) allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let M := keys.foldl (fun m e => max m e.1.val)
      ((score j).val)
    let S := (keys.map fun e => Real.exp (e.1.val - M)).sum
    let W := Real.exp ((score j).val - M)
    let El := (keys.map fun e => Real.exp (e.1.val - M) *
        (Real.exp (u * (M - e.1.val) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Ej := Real.exp (u * (M - (score j).val) + u) - 1
    let reference := if allowed j then Real.exp ((score j).val) /
        (List.finRange n).foldl (fun total i =>
          total + if allowed i then Real.exp ((score i).val) else 0) 0
      else 0
    (allowed j = true → ∀ i, allowed i = true → onGrid format (score i) = true) →
    (allowed j = true → ∀ i, allowed i = true →
      2 * |(score i).val| ≤ maxFinite) →
    (allowed j = true → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (allowed j = true → El < S) → (allowed j = true → (W + (W * Ej + η)) / (S - El) ≤ maxFinite) →
    |(Softmax.onlineWeight blocks score allowed j).val - reference| ≤
      (if allowed j then u + (1 + u) * ((El + S * Ej) / (S - El)) else 0) * |reference| +
        (if allowed j then η + (1 + u) * (η / (S - El)) else 0) :=
  (ErrorLaws.rounded format).abs_val_onlineWeight_sub_le blocks score allowed j

/-- `abs_toReal_onlineAttend_sub_le` at the rounded reals of a format, for scores and values on
its grid. -/
@[roundoff_rule]
theorem abs_rounded_onlineAttend_sub_le
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → Rounded format)
    (allowed : Fin n → Bool)
    (hfinite : ∀ i, allowed i = true → onGrid format (score i) = true)
    (hscore : ∀ i, allowed i = true → 2 * |(score i).val| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true → onGrid format (value i) = true) :
    let keys := Softmax.onlineKeys score value allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |e.2.val|) 0
    let M := keys.foldl (fun m e => max m e.1.val)
      (keys.headD (0, 0)).1.val
    let S := (keys.map fun e => Real.exp (e.1.val - M)).sum
    let O := (keys.map fun e =>
      Real.exp (e.1.val - M) * e.2.val).sum
    let El := (keys.map fun e => Real.exp (e.1.val - M) *
        (Real.exp (u * (M - e.1.val) + u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (e.1.val - M) *
        |e.2.val| *
        (Real.exp (u * (M - e.1.val) + u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    let reference := if 0 < N then (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp ((score i).val) *
          (value i).val else 0) 0 /
      (List.finRange n).foldl (fun total i =>
        total + if allowed i then Real.exp ((score i).val) else 0) 0 else 0
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    |(Softmax.onlineAttend blocks score value allowed).val -
        reference| ≤
      (if 0 < N then u + (1 + u) * (El / (S - El)) else 0) * |reference| +
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) :=
  (ErrorLaws.rounded format).abs_val_onlineAttend_sub_le blocks score value allowed hfinite
    hscore hvalue

end Rounded

section Native
open ExecFloat.Binary (ofFloat32)

/-- The host's exponential `expf`, which `Float32.exp` calls, takes a finite nonpositive argument to
a finite value in `[0, 1]`, and zero to one, as C's Annex F requires of `exp(±0)`. -/
def HostExpLaw : Prop :=
  ∀ x : Float32, ExecFloat.Binary.isFinite (ofFloat32 x : Binary32) = true →
    ExecFloat.Binary.toReal (ofFloat32 x : Binary32) ≤ 0 →
    ExecFloat.Binary.isFinite (ofFloat32 (Float32.exp x) : Binary32) = true ∧
      ExecFloat.Binary.toReal (ofFloat32 (Float32.exp x) : Binary32) ∈ Set.Icc 0 1 ∧
      (ExecFloat.Binary.toReal (ofFloat32 x : Binary32) = 0 →
        ExecFloat.Binary.toReal (ofFloat32 (Float32.exp x) : Binary32) = 1)

local notation "Λ32" =>
  (ErrorLaws.configured (by decide) : ErrorLaws Binary32)

/-- A native value with a finite import is finite. -/
private theorem isFinite_of_ofFloat32 {x : Float32}
    (hx : ExecFloat.Binary.isFinite (ofFloat32 x : Binary32) = true) : x.isFinite = true :=
  (ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx

/-- Native `Float32` has the laws through its binary32 import, when the host's `expf` is within `ε`
of the real exponential at finite nonpositive arguments and has `HostExpLaw`: the arithmetic of
finite operands imports as binary32's (`ofFloat32_add_of_isFinite` and its siblings) and
`Context.maximum` as the larger value, with binary32's rounding and unit roundoff and the larger of
its underflow allowance and `ε`. -/
noncomputable def ErrorLaws.native {ε : ℝ}
    (herror : ∀ x : Float32, ExecFloat.Binary.isFinite (ofFloat32 x : Binary32) = true →
      ExecFloat.Binary.toReal (ofFloat32 x : Binary32) ≤ 0 →
      |ExecFloat.Binary.toReal (ofFloat32 (Float32.exp x) : Binary32) -
        Real.exp (ExecFloat.Binary.toReal (ofFloat32 x : Binary32))| ≤ ε)
    (hexp : HostExpLaw) : ErrorLaws Float32 where
  val x := ExecFloat.Binary.toReal (ofFloat32 x : Binary32)
  fin x := ExecFloat.Binary.isFinite (ofFloat32 x : Binary32)
  round := Model.roundAt FloatFormat.binary32
  u := Model.unitRoundoffAt FloatFormat.binary32
  η := max (Model.underflowErrorAt FloatFormat.binary32) ε
  maxFinite := Model.toReal (Model.posMaxFinite FloatFormat.binary32)
  u_pos := Model.unitRoundoffAt_pos FloatFormat.binary32
  u_lt_one := Model.unitRoundoffAt_lt_one FloatFormat.binary32
  η_pos := by
    set_option maxRecDepth 1024 in
    exact lt_max_of_lt_left (Model.underflowErrorAt_pos FloatFormat.binary32)
  one_le_maxFinite := Model.one_le_toReal_posMaxFinite FloatFormat.binary32
  round_error r := (Model.mixedError_roundAt FloatFormat.binary32 r).mono le_rfl
    (le_max_left _ _)
  round_nonpos h := Model.roundAt_nonpos FloatFormat.binary32 h
  round_zero := Model.roundAt_zero FloatFormat.binary32
  fin_zero := by
    rw [Roundoff.ofFloat32_zero]
    exact ExecFloat.Binary.isFinite_zero
  val_zero := by
    rw [Roundoff.ofFloat32_zero]
    exact ExecFloat.Binary.toReal_zero
  add_finite {x y x₀ r a} hx hy bound range := by
    rw [ExecFloat.Binary.ofFloat32_add_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)]
    exact ExecFloat.Binary.isFinite_add_of_mixedError hx hy bound range
  add_rounding {x y} hx hy h := by
    rw [ExecFloat.Binary.ofFloat32_add_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)] at h ⊢
    exact ExecFloat.Binary.add_rounding h
  sub_finite {x y x₀ r a} hx hy bound range := by
    rw [ExecFloat.Binary.ofFloat32_sub_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)]
    exact ExecFloat.Binary.isFinite_sub_of_mixedError hx hy bound range
  sub_rounding {x y} hx hy h := by
    rw [ExecFloat.Binary.ofFloat32_sub_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)] at h ⊢
    exact ExecFloat.Binary.sub_rounding h
  sub_eq_round {x y} hx hy h := by
    rw [ExecFloat.Binary.ofFloat32_sub_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)] at h ⊢
    exact ExecFloat.Binary.toReal_sub_eq_roundAt h
  mul_finite {x y x₀ r a} hx hy bound range := by
    rw [ExecFloat.Binary.ofFloat32_mul_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)]
    exact ExecFloat.Binary.isFinite_mul_of_mixedError hx hy bound range
  mul_rounding {x y} hx hy h := by
    rw [ExecFloat.Binary.ofFloat32_mul_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)] at h ⊢
    exact (ExecFloat.Binary.mul_rounding h).mono le_rfl (le_max_left _ _)
  mul_finite_of_mem_Icc {s x} hs hx h01 := by
    rw [ExecFloat.Binary.ofFloat32_mul_of_isFinite s x (isFinite_of_ofFloat32 hs)
      (isFinite_of_ofFloat32 hx)]
    exact ErrorLaws.mul_finite_of_mem_Icc Λ32 hs hx h01
  mul_of_abs_eq_one_left {x y} hx hy h := by
    rw [ExecFloat.Binary.ofFloat32_mul_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)]
    exact ExecFloat.Binary.toReal_mul_of_abs_toReal_eq_one_left hx hy h
  div_finite {x y x₀ r a} hx hy hy0 bound range := by
    rw [ExecFloat.Binary.ofFloat32_div_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)]
    exact ErrorLaws.div_finite Λ32 hx hy hy0 bound range
  div_rounding {x y} hx hy h := by
    rw [ExecFloat.Binary.ofFloat32_div_of_isFinite x y (isFinite_of_ofFloat32 hx)
      (isFinite_of_ofFloat32 hy)] at h ⊢
    exact (ExecFloat.Binary.div_rounding hy h).mono le_rfl (le_max_left _ _)
  maximum hx hy :=
    ⟨Roundoff.isFinite_ofFloat32_contextMaximum hx hy,
      Roundoff.toReal_ofFloat32_contextMaximum hx hy⟩
  context_fin {x} hx := by
    rw [Roundoff.context_isFinite_float32]
    exact isFinite_of_ofFloat32 hx
  exp_error {x} hx hx0 := by
    obtain ⟨hfin, hmem, -⟩ := hexp x hx hx0
    refine ⟨hfin, hmem, (herror x hx hx0).trans ?_⟩
    exact le_add_of_nonneg_of_le (mul_nonneg (Model.unitRoundoffAt_pos _).le
      (Real.exp_pos _).le) (le_max_right _ _)
  exp_zero {x} hx hx0 := (hexp x hx hx0.le).2.2 hx0

local notation "u" => Model.unitRoundoffAt FloatFormat.binary32
local notation "maxFinite" => Model.toReal (Model.posMaxFinite FloatFormat.binary32)

/-- `abs_toReal_onlineWeight_sub_le` at native `Float32` through its binary32 import, when the
host's `expf` meets its contract with domain `expDomain` and bound `expError` at the finite
nonpositive arguments and has `HostExpLaw`. -/
@[roundoff_rule]
theorem abs_native_onlineWeight_sub_le {expDomain : ℝ → Prop} {expError : ℝ}
    (hcontract : ∀ x : Float32, ExecFloat.Binary.isFinite (ofFloat32 x : Binary32) = true →
      expDomain (ExecFloat.Binary.toReal (ofFloat32 x : Binary32)) →
      |ExecFloat.Binary.toReal (ofFloat32 (Float32.exp x) : Binary32) -
        Real.exp (ExecFloat.Binary.toReal (ofFloat32 x : Binary32))| ≤ expError)
    (hdomain : ∀ r : ℝ, r ≤ 0 → expDomain r) (hexp : HostExpLaw)
    (blocks : Softmax.BlockPartition) {n : Nat} (score : Fin n → Float32)
    (allowed : Fin n → Bool) (j : Fin n) :
    let η := max (Model.underflowErrorAt FloatFormat.binary32) expError
    let keys := Softmax.onlineKeys score (fun _ => 0) allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let M := keys.foldl (fun m e => max m (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32)))
      (ExecFloat.Binary.toReal (ofFloat32 (score j) : Binary32))
    let S := (keys.map fun e =>
      Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M)).sum
    let W := Real.exp (ExecFloat.Binary.toReal (ofFloat32 (score j) : Binary32) - M)
    let El := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M) *
        (Real.exp (u * (M - ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32)) +
          u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Ej := Real.exp (u * (M - ExecFloat.Binary.toReal (ofFloat32 (score j) : Binary32)) + u) - 1
    let reference := if allowed j then
        Real.exp (ExecFloat.Binary.toReal (ofFloat32 (score j) : Binary32)) /
          (List.finRange n).foldl (fun total i => total + if allowed i then
            Real.exp (ExecFloat.Binary.toReal (ofFloat32 (score i) : Binary32)) else 0) 0
      else 0
    (allowed j = true → ∀ i, allowed i = true →
      ExecFloat.Binary.isFinite (ofFloat32 (score i) : Binary32) = true) →
    (allowed j = true → ∀ i, allowed i = true →
      2 * |ExecFloat.Binary.toReal (ofFloat32 (score i) : Binary32)| ≤ maxFinite) →
    (allowed j = true → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (allowed j = true → El < S) → (allowed j = true → (W + (W * Ej + η)) / (S - El) ≤ maxFinite) →
    |ExecFloat.Binary.toReal (ofFloat32 (Softmax.onlineWeight blocks score allowed j) : Binary32) -
        reference| ≤
      (if allowed j then u + (1 + u) * ((El + S * Ej) / (S - El)) else 0) * |reference| +
        (if allowed j then η + (1 + u) * (η / (S - El)) else 0) :=
  (ErrorLaws.native (fun x hx hx0 => hcontract x hx (hdomain _ hx0))
    hexp).abs_val_onlineWeight_sub_le blocks score allowed j

/-- `abs_toReal_onlineAttend_sub_le` at native `Float32` through its binary32 import, when the
host's `expf` meets its contract with domain `expDomain` and bound `expError` at the finite
nonpositive arguments and has `HostExpLaw`. -/
@[roundoff_rule]
theorem abs_native_onlineAttend_sub_le {expDomain : ℝ → Prop} {expError : ℝ}
    (hcontract : ∀ x : Float32, ExecFloat.Binary.isFinite (ofFloat32 x : Binary32) = true →
      expDomain (ExecFloat.Binary.toReal (ofFloat32 x : Binary32)) →
      |ExecFloat.Binary.toReal (ofFloat32 (Float32.exp x) : Binary32) -
        Real.exp (ExecFloat.Binary.toReal (ofFloat32 x : Binary32))| ≤ expError)
    (hdomain : ∀ r : ℝ, r ≤ 0 → expDomain r) (hexp : HostExpLaw)
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → Float32)
    (allowed : Fin n → Bool)
    (hfinite : ∀ i, allowed i = true →
      ExecFloat.Binary.isFinite (ofFloat32 (score i) : Binary32) = true)
    (hscore : ∀ i, allowed i = true →
      2 * |ExecFloat.Binary.toReal (ofFloat32 (score i) : Binary32)| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true →
      ExecFloat.Binary.isFinite (ofFloat32 (value i) : Binary32) = true) :
    let η := max (Model.underflowErrorAt FloatFormat.binary32) expError
    let keys := Softmax.onlineKeys score value allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |ExecFloat.Binary.toReal (ofFloat32 e.2 : Binary32)|) 0
    let M := keys.foldl (fun m e => max m (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32)))
      (ExecFloat.Binary.toReal (ofFloat32 (keys.headD (0, 0)).1 : Binary32))
    let S := (keys.map fun e =>
      Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M)).sum
    let O := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M) *
      ExecFloat.Binary.toReal (ofFloat32 e.2 : Binary32)).sum
    let El := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M) *
        (Real.exp (u * (M - ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32)) +
          u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M) *
        |ExecFloat.Binary.toReal (ofFloat32 e.2 : Binary32)| *
        (Real.exp (u * (M - ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32)) +
          u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    let reference := if 0 < N then (List.finRange n).foldl (fun total i =>
        total + if allowed i then
          Real.exp (ExecFloat.Binary.toReal (ofFloat32 (score i) : Binary32)) *
            ExecFloat.Binary.toReal (ofFloat32 (value i) : Binary32) else 0) 0 /
      (List.finRange n).foldl (fun total i => total + if allowed i then
        Real.exp (ExecFloat.Binary.toReal (ofFloat32 (score i) : Binary32)) else 0) 0 else 0
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    |ExecFloat.Binary.toReal (ofFloat32 (Softmax.onlineAttend blocks score value allowed) :
          Binary32) - reference| ≤
      (if 0 < N then u + (1 + u) * (El / (S - El)) else 0) * |reference| +
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) :=
  (ErrorLaws.native (fun x hx hx0 => hcontract x hx (hdomain _ hx0))
    hexp).abs_val_onlineAttend_sub_le blocks score value allowed hfinite hscore hvalue

/-- `abs_native_onlineAttend_sub_le` through `Context.orFinite`, the form in which attention reads
the online average. -/
@[roundoff_rule]
theorem abs_native_orFinite_onlineAttend_sub_le {expDomain : ℝ → Prop} {expError : ℝ}
    (hcontract : ∀ x : Float32, ExecFloat.Binary.isFinite (ofFloat32 x : Binary32) = true →
      expDomain (ExecFloat.Binary.toReal (ofFloat32 x : Binary32)) →
      |ExecFloat.Binary.toReal (ofFloat32 (Float32.exp x) : Binary32) -
        Real.exp (ExecFloat.Binary.toReal (ofFloat32 x : Binary32))| ≤ expError)
    (hdomain : ∀ r : ℝ, r ≤ 0 → expDomain r) (hexp : HostExpLaw)
    (blocks : Softmax.BlockPartition) {n : Nat} (score value : Fin n → Float32)
    (allowed : Fin n → Bool) (fallback : Unit → Float32)
    (hfinite : ∀ i, allowed i = true →
      ExecFloat.Binary.isFinite (ofFloat32 (score i) : Binary32) = true)
    (hscore : ∀ i, allowed i = true →
      2 * |ExecFloat.Binary.toReal (ofFloat32 (score i) : Binary32)| ≤ maxFinite)
    (hvalue : ∀ i, allowed i = true →
      ExecFloat.Binary.isFinite (ofFloat32 (value i) : Binary32) = true) :
    let η := max (Model.underflowErrorAt FloatFormat.binary32) expError
    let keys := Softmax.onlineKeys score value allowed
    let N := keys.length
    let B := if blocks.size = 0 then N else min blocks.size N
    let T := (List.toChunks blocks.size keys).length
    let V := keys.foldl (fun m e => max m |ExecFloat.Binary.toReal (ofFloat32 e.2 : Binary32)|) 0
    let M := keys.foldl (fun m e => max m (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32)))
      (ExecFloat.Binary.toReal (ofFloat32 (keys.headD (0, 0)).1 : Binary32))
    let S := (keys.map fun e =>
      Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M)).sum
    let O := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M) *
      ExecFloat.Binary.toReal (ofFloat32 e.2 : Binary32)).sum
    let El := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M) *
        (Real.exp (u * (M - ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32)) +
          u * (B + 3 * T - 1)) - 1)).sum +
      T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η
    let Eo := (keys.map fun e => Real.exp (ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32) - M) *
        |ExecFloat.Binary.toReal (ofFloat32 e.2 : Binary32)| *
        (Real.exp (u * (M - ExecFloat.Binary.toReal (ofFloat32 e.1 : Binary32)) +
          u * (B + 3 * T)) - 1)).sum +
      T * residualGrowth u η ^ T *
        blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V)
    let reference := if 0 < N then (List.finRange n).foldl (fun total i =>
        total + if allowed i then
          Real.exp (ExecFloat.Binary.toReal (ofFloat32 (score i) : Binary32)) *
            ExecFloat.Binary.toReal (ofFloat32 (value i) : Binary32) else 0) 0 /
      (List.finRange n).foldl (fun total i => total + if allowed i then
        Real.exp (ExecFloat.Binary.toReal (ofFloat32 (score i) : Binary32)) else 0) 0 else 0
    (0 < N → (N : ℝ) * 1 * Real.exp (u * (B + 3 * T - 1)) +
        T * residualGrowth u η ^ T * blockResidual u η N B 1 (u * (B + 3 * T - 1)) η ≤
      maxFinite) →
    (0 < N → (N : ℝ) * V * Real.exp (u * (B + 3 * T)) +
        T * residualGrowth u η ^ T *
          blockResidual u η N B V (u * (B + 3 * T)) (productResidual u η 0 0 V) ≤
      maxFinite) →
    (0 < N → El < S) → (0 < N → (|O| + Eo) / (S - El) ≤ maxFinite) →
    |ExecFloat.Binary.toReal (ofFloat32
          (Context.orFinite (Softmax.onlineAttend blocks score value allowed) fallback) :
          Binary32) - reference| ≤
      (if 0 < N then u + (1 + u) * (El / (S - El)) else 0) * |reference| +
        (if 0 < N then (1 + u) * (Eo / (S - El)) + η else 0) :=
  (ErrorLaws.native (fun x hx hx0 => hcontract x hx (hdomain _ hx0))
    hexp).abs_val_orFinite_onlineAttend_sub_le blocks score value allowed fallback hfinite hscore
    hvalue

end Native

end TorchLean.Softmax.Online
