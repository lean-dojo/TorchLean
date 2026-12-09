/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Algebra
public import TorchLean.Tensor.Layers.Conv

/-!
# Convolution index sums

The executable convolution loops index tensors with unbounded `List Nat` lists and fold over index
boxes with `Conv.foldlIndices`. Here a total lookup `Tensor.getAtOrZero` is a sum of indicators over
the bounded coordinates, and an additive index fold is a finite sum over them, the forms in which
`TorchLean.Verify.CROWN.Op.Backward` pairs the transposed convolution of the backward sweep with the
input and `TorchLean.Verify.CROWN.Conv.Affine` derives the matrix of the convolution.

The forward and transpose convolution loops describe one integer relation from opposite directions:
on each axis, output index `o`, kernel index `k`, stride `s`, dilation `d` and padding `p` meet
input index `i` when `o * s + k * d = i + p`. `Conv.dilatedInputIndex?` solves it for `i` and
`Conv.dilatedOutputIndex?` for `o`. The two solvers are proved to define the same relation for an
arbitrary list of spatial axes, and the only geometric hypothesis is the standard one that every
stride is positive. With every dilation positive, the relation is injective in the kernel index
(`Conv.dilatedInputIndex?_kernel_inj`).
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open scoped BigOperators

/--
A total lookup `Tensor.getAtOrZero x indices` is the sum over all coordinates `i` of `x i` when
`indices` is the index list of `i` and zero otherwise.

One formula covers valid indices, padding and malformed or out-of-range lists: an invalid list
matches no coordinate, and the sum is zero.
-/
theorem Tensor.getAtOrZero_eq_sum_indicator {α : Type} [Storage α] [AddCommMonoid α]
    (dims : List Nat) (x : Tensor α dims) (indices : List Nat) :
    getAtOrZero x indices =
      ∑ i : Shape.Coord dims, if indices = Shape.Coord.toList dims i then x i else 0 := by
  induction dims generalizing indices with
  | nil =>
      rw [← Tensor.scalar_item x]
      cases indices <;> simp [Shape.Coord.toList, Tensor.item]
  | cons n ns ih =>
      rw [← Tensor.stackLeading_unstack x]
      rw [Fintype.sum_prod_type]
      cases indices with
      | nil =>
          simp [Shape.Coord.toList]
      | cons j js =>
          by_cases hj : j < n
          · simp only [getAtOrZero_stackLeading_cons, hj, ↓reduceDIte, Tensor.unstack_stackLeading]
            rw [ih (x.unstack ⟨j, hj⟩) js]
            symm
            rw [Finset.sum_eq_single ⟨j, hj⟩]
            · simp [Shape.Coord.toList]
            · intro head _ hne
              have hjne : j ≠ head.val := by
                intro hval
                apply hne
                apply Fin.ext
                simpa using hval.symm
              simp [Shape.Coord.toList, hjne]
            · simp
          · simp only [getAtOrZero_stackLeading_cons, hj, ↓reduceDIte]
            symm
            apply Finset.sum_eq_zero
            intro head _
            have hjne : j ≠ head.val := by
              intro hval
              apply hj
              simp [hval, head.isLt]
            simp [Shape.Coord.toList, hjne]

/-- The executable nested index fold, accumulating `f` by addition, is `init` plus the finite sum
of `f` over the bounded coordinates. -/
theorem Conv.foldlIndices_add {α : Type} [AddCommMonoid α] (dims : List Nat)
    (init : α) (f : List Nat → α) :
    foldlIndices dims init (fun acc i => acc + f i) =
      init + ∑ i : Shape.Coord dims, f (Shape.Coord.toList dims i) := by
  induction dims generalizing init f with
  | nil =>
      change init + f [] = init + ∑ _i : PUnit, f []
      rw [Fintype.sum_unique]
  | cons n ns ih =>
      simp only [foldlIndices]
      simp_rw [ih]
      rw [TorchLean.List.finRange_foldl_add_eq_add_sum]
      simp [Shape.Coord.toList, Fintype.sum_prod_type]

/-! ## The index relation of the forward and transpose loops -/

/-- Every stride in a runtime list is positive. -/
def Conv.PositiveStrides (stride : List Nat) : Prop :=
  ∀ s ∈ stride, 0 < s

/-- The output index that reads input index `inIdx` at kernel offset `kIdx`, with per-axis
`stride`, `dilation` and leading padding `paddingBefore`: on each axis the solution `o` of
`o * s + k * d = i + p`, that is `(i + p - k * d) / s`. The result is `none` when some axis has a
zero stride, `i + p < k * d`, or a stride that does not divide `i + p - k * d`. -/
def Conv.dilatedOutputIndex? (inIdx kIdx stride dilation paddingBefore : List Nat) :
    Option (List Nat) :=
  match inIdx, kIdx, stride, dilation, paddingBefore with
  | [], [], [], [], [] => some []
  | i :: is, k :: ks, s :: ss, d :: ds, p :: ps =>
      if s = 0 then
        none
      else if _h : i + p < k * d then
        none
      else if _hs : (i + p - k * d) % s = 0 then
        match dilatedOutputIndex? is ks ss ds ps with
        | none => none
        | some rest => some ((i + p - k * d) / s :: rest)
      else
        none
  | _, _, _, _, _ => none

/-- For positive strides, solving a forward convolution index and then solving backwards recovers
the output index. -/
theorem Conv.dilatedOutputIndex?_of_input
    {outIdx kIdx stride dilation padding inIdx : List Nat}
    (hStride : PositiveStrides stride)
    (hForward : dilatedInputIndex? outIdx kIdx stride dilation padding = some inIdx) :
    dilatedOutputIndex? inIdx kIdx stride dilation padding = some outIdx := by
  induction outIdx generalizing kIdx stride dilation padding inIdx with
  | nil =>
      cases kIdx <;> cases stride <;> cases dilation <;> cases padding <;>
        simp_all [dilatedInputIndex?, dilatedOutputIndex?]
  | cons o os ih =>
      cases kIdx with
      | nil => simp [dilatedInputIndex?] at hForward
      | cons k ks =>
          cases stride with
          | nil => simp [dilatedInputIndex?] at hForward
          | cons s ss =>
              cases dilation with
              | nil => simp [dilatedInputIndex?] at hForward
              | cons d ds =>
                  cases padding with
                  | nil => simp [dilatedInputIndex?] at hForward
                  | cons p ps =>
                      have hs : 0 < s := hStride s (by simp)
                      have hss : PositiveStrides ss := fun t ht => hStride t (by simp [ht])
                      simp only [dilatedInputIndex?] at hForward
                      split at hForward
                      · contradiction
                      · split at hForward
                        · contradiction
                        · rename_i rest hRest
                          cases hForward
                          have hp : p ≤ o * s + k * d := Nat.le_of_not_gt ‹¬o * s + k * d < p›
                          have hRestore : o * s + k * d - p + p = o * s + k * d :=
                            Nat.sub_add_cancel hp
                          have hSub : o * s + k * d - k * d = o * s := Nat.add_sub_cancel _ _
                          have hLe : ¬o * s + k * d < k * d := by omega
                          simp only [dilatedOutputIndex?]
                          rw [ite_eq_right hs.ne', hRestore, dite_eq_right hLe, hSub,
                            dite_eq_left (Nat.mul_mod_left o s), ih hss hRest,
                            Nat.mul_div_cancel o hs]

/-- Solving a transpose convolution index and then solving forwards recovers the input index. -/
theorem Conv.dilatedInputIndex?_of_output
    {inIdx kIdx stride dilation padding outIdx : List Nat}
    (hTranspose : dilatedOutputIndex? inIdx kIdx stride dilation padding = some outIdx) :
    dilatedInputIndex? outIdx kIdx stride dilation padding = some inIdx := by
  induction inIdx generalizing kIdx stride dilation padding outIdx with
  | nil =>
      cases kIdx <;> cases stride <;> cases dilation <;> cases padding <;>
        simp_all [dilatedInputIndex?, dilatedOutputIndex?]
  | cons i is ih =>
      cases kIdx with
      | nil => simp [dilatedOutputIndex?] at hTranspose
      | cons k ks =>
          cases stride with
          | nil => simp [dilatedOutputIndex?] at hTranspose
          | cons s ss =>
              cases dilation with
              | nil => simp [dilatedOutputIndex?] at hTranspose
              | cons d ds =>
                  cases padding with
                  | nil => simp [dilatedOutputIndex?] at hTranspose
                  | cons p ps =>
                      simp only [dilatedOutputIndex?] at hTranspose
                      split at hTranspose
                      · contradiction
                      · split at hTranspose
                        · contradiction
                        · split at hTranspose
                          · rename_i hMod
                            split at hTranspose
                            · contradiction
                            · rename_i rest hRest
                              cases hTranspose
                              have hDivMul : (i + p - k * d) / s * s = i + p - k * d :=
                                Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hMod)
                              have hIndex : (i + p - k * d) / s * s + k * d = i + p := by
                                omega
                              have hNotLt : ¬i + p < p := by omega
                              simp only [dilatedInputIndex?]
                              rw [hIndex, dite_eq_right hNotLt, ih hRest, Nat.add_sub_cancel]
                          · contradiction

/-- For positive strides, the forward and transpose index solvers define the same relation. -/
theorem Conv.dilatedInputIndex?_eq_some_iff
    {outIdx kIdx stride dilation padding inIdx : List Nat}
    (hStride : PositiveStrides stride) :
    dilatedInputIndex? outIdx kIdx stride dilation padding = some inIdx ↔
      dilatedOutputIndex? inIdx kIdx stride dilation padding = some outIdx :=
  ⟨dilatedOutputIndex?_of_input hStride, dilatedInputIndex?_of_output⟩

/-- Positive dilation makes the spatial input-index relation injective in the kernel index. -/
theorem Conv.dilatedInputIndex?_kernel_inj
    {outIdx left right stride dilation padding inputIdx : List Nat}
    (hdil : ∀ d ∈ dilation, 0 < d)
    (hl : dilatedInputIndex? outIdx left stride dilation padding = some inputIdx)
    (hr : dilatedInputIndex? outIdx right stride dilation padding = some inputIdx) :
    left = right := by
  induction outIdx generalizing left right stride dilation padding inputIdx with
  | nil =>
      cases left <;> cases right <;> cases stride <;> cases dilation <;> cases padding <;>
        simp_all [dilatedInputIndex?]
  | cons o os ih =>
      cases left with
      | nil => simp [dilatedInputIndex?] at hl
      | cons l ls =>
          cases right with
          | nil => simp [dilatedInputIndex?] at hr
          | cons r rs =>
              cases stride with
              | nil => simp [dilatedInputIndex?] at hl
              | cons s ss =>
                  cases dilation with
                  | nil => simp [dilatedInputIndex?] at hl
                  | cons d ds =>
                      cases padding with
                      | nil => simp [dilatedInputIndex?] at hl
                      | cons p ps =>
                          simp only [dilatedInputIndex?] at hl hr
                          split at hl
                          · contradiction
                          · rename_i hleft
                            split at hr
                            · contradiction
                            · rename_i hright
                              cases hlt : dilatedInputIndex? os ls ss ds ps with
                              | none => simp [hlt] at hl
                              | some il =>
                                  cases hrt : dilatedInputIndex? os rs ss ds ps with
                                  | none => simp [hrt] at hr
                                  | some ir =>
                                      simp only [hlt, Option.some.injEq] at hl
                                      simp only [hrt, Option.some.injEq] at hr
                                      have hc := List.cons.inj (hl.trans hr.symm)
                                      have hd : 0 < d := hdil d (by simp)
                                      have hp : l * d = r * d := by omega
                                      have hhead := Nat.eq_of_mul_eq_mul_right hd hp
                                      have htail := ih (fun d hm => hdil d (by simp [hm])) hlt
                                        (hc.2 ▸ hrt)
                                      exact congrArg₂ List.cons hhead htail

end TorchLean
