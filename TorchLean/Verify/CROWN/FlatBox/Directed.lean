/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Transfer
public import TorchLean.Verify.CROWN.BoundOps.Interval
public import TorchLean.Verify.CROWN.BoundOps.Lawful
public import TorchLean.Tensor.List
public import TorchLean.Tensor.Numeric.Real

/-!
# Directed enclosure of the flat-box transfers

`RowEncloses box n f` says that a box of width `n` encloses the real coordinates `f` once its
directed endpoints are read as reals (`LawfulBoundOps.toReal`). The `_encloses` lemmas show that
the transfers of `TorchLean.Verify.CROWN.FlatBox.Transfer` keep this enclosure: the box arithmetic
(`Box.add_encloses`, `sub`, `mul`, `max`, `min`) and the length check that aligns two flat boxes
(`FlatBox.zip?_encloses`), negation, ReLU, the unary enclosures, SiLU, directed sums
(`sum_encloses`, `Box.sum_encloses`), the affine layer at every row
(`FlatBox.linear?_encloses`) and the checked concatenation (`Box.cat?_encloses`). The
soundness proof of the rounded IBP pass in `CROWN.Op.Directed` applies them at each node.
-/

@[expose] public section

open FloatLib.Numerics (Interval MathFunctions)

namespace TorchLean.CROWN.Directed

open Tensor
open CROWN.Interval (mul_encloses)
open LawfulBoundOps (toReal_minimum toReal_maximum)
open scoped BigOperators

noncomputable section

open Graph

variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]

local notation "value" => LawfulBoundOps.toReal (α := α)

/-- `box` has width `n`, and for each `i < n` its endpoints at `i`, read through `toReal`, bound
`f i` from below and above. -/
def RowEncloses (box : FlatBox α) (n : Nat) (f : Nat → ℝ) : Prop :=
  box.dim = n ∧ ∀ i : Fin n,
    value (getAtOrZero box.box.lo [i.val]) ≤ f i.val ∧
      f i.val ≤ value (getAtOrZero box.box.hi [i.val])

/-- Enclosure depends only on the coordinates below the box width. -/
theorem RowEncloses.congr {box : FlatBox α} {n : Nat} {f g : Nat → ℝ}
    (h : RowEncloses box n f) (hfg : ∀ i : Fin n, g i.val = f i.val) : RowEncloses box n g :=
  ⟨h.1, fun i => by simpa only [hfg i] using h.2 i⟩

/-- The ReLU of an endpoint denotes the real ReLU of its value. -/
theorem toReal_relu (a : α) : value (Activation.relu a) = max (value a) 0 := by
  unfold Activation.relu
  split
  next h =>
    rw [LawfulBoundOps.toReal_eq_of_beq h, LawfulBoundOps.toReal_zero (α := α), max_self]
  next => rw [LawfulBoundOps.toReal_max, (LawfulBoundOps.toReal_zero (α := α))]

/-- `RowEncloses` at the width of the box, stated with `getScalar` in place of
`Tensor.getAtOrZero`. -/
theorem rowEncloses_iff {d : Nat} {lo hi : Tensor α [d]} {f : Nat → ℝ} :
    RowEncloses ⟨d, lo, hi⟩ d f ↔
      ∀ i : Fin d, value (lo.getScalar i) ≤ f i.val ∧ f i.val ≤ value (hi.getScalar i) := by
  simp only [RowEncloses, Tensor.getAtOrZero_eq_getScalar, true_and]

end
end TorchLean.CROWN.Directed

namespace TorchLean.CROWN.FlatBox
noncomputable section
open TorchLean.CROWN.Directed
open TorchLean.Tensor
open TorchLean.CROWN.Graph
open CROWN.Interval (mul_encloses)
open TorchLean.CROWN.LawfulBoundOps (toReal_minimum toReal_maximum)
open scoped BigOperators
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The intersection of two boxes that enclose `f` (`combine .meet`) encloses it. -/
theorem meet_encloses {A B C : FlatBox α} {n : Nat} {f : Nat → ℝ} (hA : RowEncloses A n f)
    (hB : RowEncloses B n f) (h : A.combine .meet B = .ok C) : RowEncloses C n f := by
  obtain ⟨d, alo, ahi⟩ := A
  obtain ⟨d', blo, bhi⟩ := B
  have hd : d = n := hA.1
  have hd' : d' = n := hB.1
  subst hd hd'
  simp only [combine, dite_true] at h
  split at h
  · obtain rfl := Except.ok.inj h
    rw [rowEncloses_iff] at hA hB ⊢
    intro i
    obtain ⟨ha₁, ha₂⟩ := hA i
    obtain ⟨hb₁, hb₂⟩ := hB i
    simp only [getScalar_ofFn, Fin.cast_eq_self, Combine.endpoint]
    constructor
    · split_ifs
      · exact hb₁
      · exact ha₁
      · rw [toReal_maximum]
        exact max_le ha₁ hb₁
    · split_ifs
      · exact hb₂
      · exact ha₂
      · rw [toReal_minimum]
        exact le_min ha₂ hb₂
  · cases h

/-- The hull of two boxes (`combine .hull`) that enclose `f` and `g` encloses a function that is one
of them at each coordinate below `n`. -/
theorem hull_encloses {A B C : FlatBox α} {n : Nat} {f g k : Nat → ℝ} (hA : RowEncloses A n f)
    (hB : RowEncloses B n g) (hk : ∀ i < n, k i = f i ∨ k i = g i)
    (h : A.combine .hull B = .ok C) : RowEncloses C n k := by
  obtain ⟨d, alo, ahi⟩ := A
  obtain ⟨d', blo, bhi⟩ := B
  have hd : d = n := hA.1
  have hd' : d' = n := hB.1
  subst hd hd'
  simp only [combine, dite_true] at h
  split at h
  · obtain rfl := Except.ok.inj h
    rw [rowEncloses_iff] at hA hB ⊢
    intro i
    simp only [getScalar_ofFn, Fin.cast_eq_self, Combine.endpoint, toReal_minimum,
      toReal_maximum]
    rcases hk i i.isLt with hki | hki <;> rw [hki]
    · exact ⟨(min_le_left _ _).trans (hA i).1, (hA i).2.trans (le_max_left _ _)⟩
    · exact ⟨(min_le_right _ _).trans (hB i).1, (hB i).2.trans (le_max_right _ _)⟩
  · cases h

end
end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Box
noncomputable section
open TorchLean.CROWN.Directed
open TorchLean.Tensor
open CROWN.Interval (mul_encloses)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- Interval addition encloses the sum of enclosed coordinates. -/
theorem add_encloses {n : Nat} {B₁ B₂ : Box α [n]} {f g : Nat → ℝ}
    (hx : RowEncloses ⟨n, B₁⟩ n f) (hy : RowEncloses ⟨n, B₂⟩ n g) :
    RowEncloses ⟨n, B₁.add B₂⟩ n fun i => f i + g i := by
  obtain ⟨l₁, u₁⟩ := B₁
  obtain ⟨l₂, u₂⟩ := B₂
  rw [rowEncloses_iff] at hx hy
  refine rowEncloses_iff.2 fun i => ?_
  simp only [getScalar_zipWith]
  exact ⟨(LawfulBoundOps.addDown_le _ _).trans (add_le_add (hx i).1 (hy i).1),
    (add_le_add (hx i).2 (hy i).2).trans (LawfulBoundOps.le_addUp _ _)⟩

/-- Interval subtraction encloses the difference of enclosed coordinates. -/
theorem sub_encloses {n : Nat} {B₁ B₂ : Box α [n]} {f g : Nat → ℝ}
    (hx : RowEncloses ⟨n, B₁⟩ n f) (hy : RowEncloses ⟨n, B₂⟩ n g) :
    RowEncloses ⟨n, B₁.sub B₂⟩ n fun i => f i - g i := by
  obtain ⟨l₁, u₁⟩ := B₁
  obtain ⟨l₂, u₂⟩ := B₂
  rw [rowEncloses_iff] at hx hy
  refine rowEncloses_iff.2 fun i => ?_
  simp only [getScalar_zipWith]
  exact ⟨(LawfulBoundOps.subDown_le _ _).trans (sub_le_sub (hx i).1 (hy i).2),
    (sub_le_sub (hx i).2 (hy i).1).trans (LawfulBoundOps.le_subUp _ _)⟩

/-- The four-corner product box encloses the product of enclosed coordinates. -/
theorem mul_encloses {n : Nat} {B₁ B₂ : Box α [n]} {f g : Nat → ℝ}
    (hx : RowEncloses ⟨n, B₁⟩ n f) (hy : RowEncloses ⟨n, B₂⟩ n g) :
    RowEncloses ⟨n, B₁.mul B₂⟩ n fun i => f i * g i := by
  obtain ⟨l₁, u₁⟩ := B₁
  obtain ⟨l₂, u₂⟩ := B₂
  rw [rowEncloses_iff] at hx hy
  refine rowEncloses_iff.2 fun i => ?_
  simp only [getScalar_ofFn]
  exact Interval.mul_encloses (hx i) (hy i)

/-- Componentwise maximum preserves enclosure in both operands. -/
theorem maximum_encloses {n : Nat} {B₁ B₂ : Box α [n]} {f g : Nat → ℝ}
    (hx : RowEncloses ⟨n, B₁⟩ n f) (hy : RowEncloses ⟨n, B₂⟩ n g) :
    RowEncloses ⟨n, B₁.maximum B₂⟩ n fun i => max (f i) (g i) := by
  obtain ⟨l₁, u₁⟩ := B₁
  obtain ⟨l₂, u₂⟩ := B₂
  rw [rowEncloses_iff] at hx hy
  refine rowEncloses_iff.2 fun i => ?_
  simp only [getScalar_zipWith, LawfulBoundOps.toReal_max]
  exact ⟨max_le_max (hx i).1 (hy i).1, max_le_max (hx i).2 (hy i).2⟩

/-- Componentwise minimum preserves enclosure in both operands. -/
theorem minimum_encloses {n : Nat} {B₁ B₂ : Box α [n]} {f g : Nat → ℝ}
    (hx : RowEncloses ⟨n, B₁⟩ n f) (hy : RowEncloses ⟨n, B₂⟩ n g) :
    RowEncloses ⟨n, B₁.minimum B₂⟩ n fun i => min (f i) (g i) := by
  obtain ⟨l₁, u₁⟩ := B₁
  obtain ⟨l₂, u₂⟩ := B₂
  rw [rowEncloses_iff] at hx hy
  refine rowEncloses_iff.2 fun i => ?_
  simp only [getScalar_zipWith, LawfulBoundOps.toReal_min]
  exact ⟨min_le_min (hx i).1 (hy i).1, min_le_min (hx i).2 (hy i).2⟩

end
end TorchLean.CROWN.Box

namespace TorchLean.CROWN.FlatBox
noncomputable section
open TorchLean.CROWN.Directed
open TorchLean.Tensor
open TorchLean.CROWN.Graph
open TorchLean.CROWN.LawfulBoundOps (toReal_minimum toReal_maximum)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- `zip? op` of two boxes that enclose `f` and `g` encloses `F (f i) (g i)` when `op` does on
every pair of vector boxes of one length. -/
theorem zip?_encloses {op : ∀ {n : Nat}, Box α [n] → Box α [n] → Box α [n]} {F : ℝ → ℝ → ℝ}
    (hop : ∀ {n : Nat} {B₁ B₂ : Box α [n]} {f g : Nat → ℝ}, RowEncloses ⟨n, B₁⟩ n f →
      RowEncloses ⟨n, B₂⟩ n g → RowEncloses ⟨n, op B₁ B₂⟩ n fun i => F (f i) (g i))
    {x y box : FlatBox α} {n : Nat} {f g : Nat → ℝ}
    (hx : RowEncloses x n f) (hy : RowEncloses y n g) (hbox : FlatBox.zip? op x y = some box) :
    RowEncloses box n fun i => F (f i) (g i) := by
  obtain ⟨dx, Bx⟩ := x
  obtain ⟨dy, By⟩ := y
  obtain rfl : dx = n := hx.1
  obtain rfl : dy = dx := hy.1
  simp only [FlatBox.zip?, dite_true, Option.some.injEq] at hbox
  subst hbox
  exact hop hx hy

/-- Directed negation encloses the negation of enclosed coordinates. -/
theorem neg_encloses {x : FlatBox α} {n : Nat} {f : Nat → ℝ}
    (hx : RowEncloses x n f) :
    RowEncloses (FlatBox.neg x) n (fun i => -f i) := by
  obtain ⟨dx, lx, ux⟩ := x
  have hdx := hx.1
  change dx = n at hdx
  subst hdx
  rw [rowEncloses_iff] at hx
  simp only [FlatBox.neg]
  rw [rowEncloses_iff]
  intro i
  simp only [getScalar_map]
  have hlo := LawfulBoundOps.subDown_le (0 : α) (ux.getScalar i)
  have hhi := LawfulBoundOps.le_subUp (0 : α) (lx.getScalar i)
  rw [(LawfulBoundOps.toReal_zero (α := α)), zero_sub] at hlo hhi
  exact ⟨hlo.trans (neg_le_neg (hx i).2), (neg_le_neg (hx i).1).trans hhi⟩

/-- Endpoint ReLU encloses the real ReLU of enclosed coordinates. -/
theorem relu_encloses {x : FlatBox α} {n : Nat} {f : Nat → ℝ}
    (hx : RowEncloses x n f) :
    RowEncloses (FlatBox.relu x) n (fun i => max (f i) 0) := by
  obtain ⟨dx, lx, ux⟩ := x
  have hdx := hx.1
  change dx = n at hdx
  subst hdx
  rw [rowEncloses_iff] at hx
  simp only [FlatBox.relu]
  rw [rowEncloses_iff]
  intro i
  simp only [getScalar_map, toReal_relu]
  exact ⟨max_le_max (hx i).1 le_rfl, max_le_max (hx i).2 le_rfl⟩

/-- If `enclose` satisfies `UnaryEnclosure F` and `mapEnclosure? enclose`, which applies it
coordinatewise, returns a box, that box encloses the image of `f` under `F`. -/
theorem mapEnclosure?_encloses
    {F : ℝ → ℝ} {enclose : Interval α → Option (Interval α)}
    (hF : UnaryEnclosure LawfulBoundOps.Contains F enclose)
    {x box : FlatBox α} {n : Nat} {f : Nat → ℝ}
    (hx : RowEncloses x n f) (hbox : FlatBox.mapEnclosure? enclose x = some box) :
    RowEncloses box n (fun i => F (f i)) := by
  obtain ⟨dx, lx, ux⟩ := x
  have hdx := hx.1
  change dx = n at hdx
  subst hdx
  rw [rowEncloses_iff] at hx
  unfold FlatBox.mapEnclosure? at hbox
  cases hb : Tensor.sequenceFinM fun i => enclose ⟨lx.getScalar i, ux.getScalar i⟩ with
  | none => simp only [hb, Option.bind_eq_bind, Option.bind_none, reduceCtorEq] at hbox
  | some bounds =>
      simp only [hb, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
        Option.some.injEq] at hbox
      subst hbox
      rw [rowEncloses_iff]
      intro i
      have hi := Tensor.sequenceFinM_get_of_eq_some hb i
      simpa only [getScalar_ofFn] using hF hi (hx i)

/-- The product of the input box and its sigmoid box (`silu?`) encloses real SiLU, although
SiLU is not monotone. -/
theorem silu?_encloses [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]
    {x box : FlatBox α} {n : Nat} {f : Nat → ℝ}
    (hx : RowEncloses x n f) (hbox : FlatBox.silu? x = some box) :
    RowEncloses box n (fun i => f i * Real.sigmoid (f i)) := by
  unfold FlatBox.silu? at hbox
  cases hg : FlatBox.mapEnclosure? NonlinearBoundOps.sigmoidBounds x with
  | none => simp [hg] at hbox
  | some gate =>
      simp only [hg, Option.bind_eq_bind, Option.bind_some] at hbox
      exact zip?_encloses Box.mul_encloses hx
        (mapEnclosure?_encloses LawfulNonlinearBoundOps.encloses.sigmoid hx hg) hbox

end
end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Directed
open Tensor
open CROWN.Interval (mul_encloses)
open LawfulBoundOps (toReal_minimum toReal_maximum)
open scoped BigOperators
noncomputable section
open Graph
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- `divBounds` with the numerator interval `[1, 1]` encloses the reciprocal. -/
theorem unaryEnclosure_inv [NonlinearBoundOps α] [LawfulNonlinearBoundOps α] :
    UnaryEnclosure LawfulBoundOps.Contains (·⁻¹)
      fun I => NonlinearBoundOps.divBounds (α := α) (.point 1) I := by
  intro I J x h hx
  have hone : LawfulBoundOps.Contains (.point (1 : α)) 1 :=
    ⟨LawfulBoundOps.toReal_one.le, LawfulBoundOps.toReal_one.ge⟩
  simpa only [one_div] using LawfulNonlinearBoundOps.encloses.div h hone hx

/-! ## Sums and affine rows -/

/-- If `initialLo` and `initialHi` bound `initial`, and `lo i` and `hi i` bound `f i` at each
index, then folding `addDown` and `addUp` over `indices` from these endpoints bounds `initial`
plus the sum of the `f i`. -/
theorem foldl_encloses {ι : Type} (indices : List ι) (lo hi : ι → α) (f : ι → ℝ)
    (initialLo initialHi : α) (initial : ℝ)
    (hlo : value initialLo ≤ initial) (hhi : initial ≤ value initialHi)
    (hterms : ∀ i ∈ indices, value (lo i) ≤ f i ∧ f i ≤ value (hi i)) :
    value (indices.foldl (fun acc i => BoundOps.addDown acc (lo i)) initialLo) ≤
        initial + (indices.map f).sum ∧
      initial + (indices.map f).sum ≤
        value (indices.foldl (fun acc i => BoundOps.addUp acc (hi i)) initialHi) := by
  induction indices generalizing initialLo initialHi initial with
  | nil => simpa using And.intro hlo hhi
  | cons i indices ih =>
      have ht := hterms i (by simp)
      have hnextLo := (LawfulBoundOps.addDown_le initialLo (lo i)).trans (add_le_add hlo ht.1)
      have hnextHi := (add_le_add hhi ht.2).trans (LawfulBoundOps.le_addUp initialHi (hi i))
      simpa only [List.foldl_cons, List.map_cons, List.sum_cons, add_assoc] using
        ih (BoundOps.addDown initialLo (lo i)) (BoundOps.addUp initialHi (hi i))
          (initial + f i) hnextLo hnextHi (fun j hj => hterms j (by simp [hj]))

/-- Directed summation over all coordinates encloses the finite real sum. -/
theorem sum_encloses
    {n : Nat} (lo hi : Fin n → α) (f : Fin n → ℝ)
    (hterms : ∀ i, value (lo i) ≤ f i ∧ f i ≤ value (hi i)) :
    value ((List.finRange n).foldl (fun acc i => BoundOps.addDown acc (lo i)) 0) ≤
        ∑ i, f i ∧
      ∑ i, f i ≤
        value ((List.finRange n).foldl (fun acc i => BoundOps.addUp acc (hi i)) 0) := by
  have h := foldl_encloses (List.finRange n) lo hi f 0 0 0
    (by simp [LawfulBoundOps.toReal_zero (α := α)]) (by simp [LawfulBoundOps.toReal_zero (α := α)])
    (fun i _ => hterms i)
  have hsum : ((List.finRange n).map f).sum = ∑ i, f i := (Fin.sum_univ_def f).symm
  simpa only [hsum, zero_add] using h

/-- For a real point `x` in `box`, row `i` of `aff.evalOnBox box` bounds row `i` of the affine
form at `x`, with its coefficients and offset read through `toReal`. -/
theorem affineEvalOnBox_encloses
    {n m : Nat} (aff : Linear α n m) (box : Box α (.dim n .scalar))
    (x : Fin n → ℝ)
    (hx : ∀ j, value (box.lo.getScalar j) ≤ x j ∧ x j ≤ value (box.hi.getScalar j))
    (i : Fin m) :
    value ((aff.evalOnBox box).lo.getScalar i) ≤
        (∑ j, value (Tensor.get2 aff.weight i j) * x j) + value (aff.bias.getScalar i) ∧
      (∑ j, value (Tensor.get2 aff.weight i j) * x j) + value (aff.bias.getScalar i) ≤
        value ((aff.evalOnBox box).hi.getScalar i) := by
  let lower (j : Fin n) := Context.minimum
    (BoundOps.mulDown (Tensor.get2 aff.weight i j) (box.lo.getScalar j))
    (BoundOps.mulDown (Tensor.get2 aff.weight i j) (box.hi.getScalar j))
  let upper (j : Fin n) := Context.maximum
    (BoundOps.mulUp (Tensor.get2 aff.weight i j) (box.lo.getScalar j))
    (BoundOps.mulUp (Tensor.get2 aff.weight i j) (box.hi.getScalar j))
  have ht (j : Fin n) :
      value (lower j) ≤ value (Tensor.get2 aff.weight i j) * x j ∧
        value (Tensor.get2 aff.weight i j) * x j ≤ value (upper j) := by
    have h := mul_encloses (al := Tensor.get2 aff.weight i j)
      (au := Tensor.get2 aff.weight i j) (bl := box.lo.getScalar j) (bu := box.hi.getScalar j)
      ⟨le_rfl, le_rfl⟩ (hx j)
    simpa only [Interval.mul, LawfulBoundOps.Contains, toReal_minimum, toReal_maximum, min_self,
      max_self, lower, upper] using h
  have hs := sum_encloses lower upper
    (fun j => value (Tensor.get2 aff.weight i j) * x j) ht
  simp only [Linear.evalOnBox, IBP.linear, Box.point, Tensor.getScalar_stackLeading]
  exact ⟨(LawfulBoundOps.addDown_le _ _).trans (add_le_add hs.1 le_rfl),
    (add_le_add hs.2 le_rfl).trans (LawfulBoundOps.le_addUp _ _)⟩

end
end TorchLean.CROWN.Directed

namespace TorchLean.CROWN.FlatBox
noncomputable section
open TorchLean.CROWN.Directed
open TorchLean.Tensor
open TorchLean.CROWN.Graph
open CROWN.Interval (mul_encloses)
open TorchLean.CROWN.LawfulBoundOps (toReal_minimum toReal_maximum)
open scoped BigOperators
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

end
end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Box
noncomputable section
open TorchLean.CROWN.Directed
open TorchLean.Tensor
open TorchLean.CROWN.Interval (mul_encloses)
open TorchLean.CROWN.LawfulBoundOps (toReal_minimum toReal_maximum)
open scoped BigOperators
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- `Box.sum` encloses the sum of all enclosed coordinates in a box of width one. -/
theorem sum_encloses {x : FlatBox α} {f : Nat → ℝ} (hx : RowEncloses x x.dim f)
    {g : Nat → ℝ} (hg : g 0 = ∑ i : Fin x.dim, f i.val) :
    RowEncloses (Box.sum x) 1 g := by
  obtain ⟨d, lx, ux⟩ := x
  rw [rowEncloses_iff] at hx
  have hs := Directed.sum_encloses (fun i => lx.getScalar i) (fun i => ux.getScalar i)
    (fun i : Fin d => f i.val) hx
  simp only [Box.sum]
  rw [rowEncloses_iff]
  intro i
  have hi : i = 0 := Subsingleton.elim _ _
  subst hi
  simpa only [getScalar_full, Fin.val_zero, hg] using hs

end
end TorchLean.CROWN.Box

namespace TorchLean.CROWN.FlatBox
noncomputable section
open TorchLean.CROWN.Directed
open TorchLean.Tensor
open TorchLean.CROWN.Graph
open CROWN.Interval (mul_encloses)
open TorchLean.CROWN.LawfulBoundOps (toReal_minimum toReal_maximum)
open scoped BigOperators
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- Entry `j` of row `r` of `rows` rows of `width` entries lies below `rows * width`. -/
theorem rowIndex_lt {rows width r j : Nat} (hr : r < rows) (hj : j < width) :
    r * width + j < rows * width := by
  rw [Nat.mul_comm r]
  exact Nat.mul_add_lt_mul_of_lt_of_lt hr hj

/-- Index `r * width + j` with `j < width` is in row `r`. -/
theorem rowIndex_div {width r j : Nat} (hj : j < width) : (r * width + j) / width = r := by
  rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hj, Nat.add_zero]

/-- Index `r * width + j` with `j < width` is entry `j` of its row. -/
theorem rowIndex_mod {width r j : Nat} (hj : j < width) : (r * width + j) % width = j := by
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]

/-- The linear transfer at `rows` rows encloses the real affine image of an enclosed input at each
row: entry `r * p.outDim + i` of the result encloses row `i` of the layer applied to the entries
`r * p.inDim + j` of the input. -/
theorem linear?_encloses {p : SomeLinear α} {rows : Nat} {x box : FlatBox α}
    {f g : Nat → ℝ} (hx : RowEncloses x (rows * p.inDim) f)
    (hg : ∀ (r : Fin rows) (i : Fin p.outDim),
      g (r.val * p.outDim + i.val) =
        (∑ j : Fin p.inDim, value (Tensor.get2 p.layer.weight i j) * f (r.val * p.inDim + j.val)) +
          value (p.layer.bias.getScalar i))
    (hbox : FlatBox.linear? p rows x = some box) :
    RowEncloses box (rows * p.outDim) g := by
  obtain ⟨n, m, ⟨W, b⟩⟩ := p
  simp only [FlatBox.linear?, hx.1, ↓reduceIte, Option.some.injEq] at hbox
  subst hbox
  rw [FlatBox.ofRows, rowEncloses_iff]
  intro k
  have hk : k.val = k.divNat.val * m + k.modNat.val := (Nat.div_add_mod' k.val m).symm
  simp only [Tensor.getScalar_ofFn, Array.getElem_ofFn]
  rw [hk, hg k.divNat k.modNat]
  refine affineEvalOnBox_encloses (⟨W, b⟩ : Linear α n m) _
    (fun j => f (k.divNat.val * n + j.val)) (fun j => ?_) k.modNat
  have hj := hx.2 ⟨_, rowIndex_lt k.divNat.isLt j.isLt⟩
  simpa only [FlatBox.row, Tensor.getScalar_ofFn] using hj

end
end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Directed
open Tensor
open CROWN.Interval (mul_encloses)
open LawfulBoundOps (toReal_minimum toReal_maximum)
open scoped BigOperators
noncomputable section
open Graph
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The real coordinates of a concatenation: the parents' coordinates `f parent` placed by
`CatLayout.cat`, the layout the executable transfer uses. -/
def realCat (layout : CROWN.CatLayout)
    (f : Fin layout.lengths.length → Nat → ℝ) (i : Nat) : ℝ :=
  getAtOrZero
    (layout.cat fun parent => Tensor.ofFn fun j => f parent j.val) [i]

private theorem rowEncloses_cast_coordinate {B : FlatBox α} {n : Nat} {f : Nat → ℝ}
    (hB : RowEncloses B n f) (hd : B.dim = n) (i : Fin n) :
    value ((hd ▸ B.box.lo).getScalar i) ≤ f i.val ∧
      f i.val ≤ value ((hd ▸ B.box.hi).getScalar i) := by
  obtain ⟨d, lo, hi⟩ := B
  dsimp only at hd
  subst d
  exact rowEncloses_iff.mp hB i

end
end TorchLean.CROWN.Directed

namespace TorchLean.CROWN.FlatBox
noncomputable section
open TorchLean.CROWN.Directed
open TorchLean.Tensor
open TorchLean.CROWN.Graph
open CROWN.Interval (mul_encloses)
open TorchLean.CROWN.LawfulBoundOps (toReal_minimum toReal_maximum)
open scoped BigOperators
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

end
end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Box
noncomputable section
open TorchLean.CROWN.Directed
open TorchLean.Tensor
open TorchLean.CROWN.Interval (mul_encloses)
open TorchLean.CROWN.LawfulBoundOps (toReal_minimum toReal_maximum)
open scoped BigOperators
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- If `cat?` succeeds and each parent's box encloses that parent's coordinates, the
result encloses their concatenation `realCat layout f`. -/
theorem cat?_encloses {layout : CROWN.CatLayout}
    {boxes : Array (FlatBox α)} {box : FlatBox α}
    {f : Fin layout.lengths.length → Nat → ℝ}
    (hbox : Box.cat? layout boxes = some box)
    (hparents : ∀ (p : Fin layout.lengths.length) (B : FlatBox α),
      boxes[p.val]? = some B → RowEncloses B (layout.parentShape p).size (f p)) :
    RowEncloses box layout.outputShape.size (realCat layout f) := by
  unfold Box.cat? at hbox
  split at hbox
  · obtain ⟨inputs, hinputs, hbox⟩ := Option.bind_eq_some_iff.mp hbox
    obtain ⟨hd, hbox⟩ := Option.dite_none_right_eq_some.mp hbox
    obtain rfl := Option.some.inj hbox
    rw [rowEncloses_iff]
    intro i
    simp only [realCat, Tensor.getAtOrZero_eq_getScalar,
        CROWN.CatLayout.cat, getScalar_ofFn]
    exact rowEncloses_cast_coordinate
      (hparents (layout.flatEquiv.symm i).1 _
        (Tensor.sequenceFinM_get_of_eq_some hinputs (layout.flatEquiv.symm i).1))
      (hd _) (layout.flatEquiv.symm i).2
  · contradiction

end
end TorchLean.CROWN.Box
