/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Data.FinEnum
public import FloatLib.Floats.Formats.BinaryInterchange.Configured
public import FloatLib.Floats.Formats.Stochastic
public import TorchLean.NN.UniversalApproximation.TensorInput
public import TorchLean.Tensor.ConfiguredBinary

/-!
# Interval semantics of ReLU networks in a binary format

We define the interval domain `FloatInterval α` over the scalars `α`: `FloatInterval.range a b`
holds the values between its endpoints, `FloatInterval.top` holds every value, NaN included, and
`FloatInterval.empty` holds none. The scalars are those of any binary format of FloatLib,
`ExecFloat (Configured.Family format code plan)`, at every width, encoding and storage, with the
operations TorchLean runs there (`TorchLean.Tensor.ConfiguredBinary`). Such a format has finitely
many values, so the hull `imageHull h B` of the image of a function `h` over a box `B` is a finite
construction: the least interval containing the image (`hull_subset`), and an exact interval image
when `h` never returns NaN and the box has a member (`exactIntervalImage_imageHull`). The point
interval of a value is `top` at a NaN, which no range holds, so every value lies in its point
(`mem_point`) and constants need no premise. The abstract operations `map g` and `map₂ g` are the
hulls of the float operations `g`, sound by `mem_imageHull`.

`Sound f F` says that the box map `F` holds `f x` on every box holding `x`, and sound maps compose
(`Sound.comp`). The abstract linear layer `linear l` follows the schedule of `Linear.forward` and is
sound at every weight and bias (`sound_linear`); with `map relu` in every coordinate it gives the
two-layer ReLU network `mlp l1 l2`, sound for `MLP.forward l1 l2` at every output width
(`sound_mlp`). At one output it is `image_mlpEval_subset`: the image of a box under
`UniversalApproximation.mlpEval l1 l2` lies in the abstract output. Only `FloatInterval.top`
contains NaN (`eq_top_of_mem`), so NaN outputs are covered as well. Membership is of format values,
not of the reals they decode to.

`ExactIntervalImage` says when an abstract evaluator computes exact interval images, over any
interval type: `FloatInterval`, or FloatLib's `Interval` of the format, whose intervals hold no NaN
since NaN is unordered. Its base case is a constant target (`exactIntervalImage_constant`).
The setting is that of Hwang, Lee, Park, Park, and Saad, *Floating-Point Neural Networks Are
Provably Robust Universal Approximators* (`arXiv:2506.16065`).
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isNaN toModel)
open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Numerics (Interval)

namespace TorchLean

open Activation (relu)

noncomputable section

/-! ## The interval domain `FloatInterval` -/

/-- The interval domain over the scalars `α`: the empty interval, the top element or a pair of
endpoints. -/
inductive FloatInterval (α : Type) where
  /-- No value. -/
  | empty : FloatInterval α
  /-- No information: every value is possible, NaN included. -/
  | top : FloatInterval α
  /-- The values between the two endpoints, inclusive. -/
  | range : α → α → FloatInterval α
  deriving Repr

namespace FloatInterval

section Order

variable {α : Type} [LE α]

/-- Concretization of an abstract interval: `empty` is no value, `top` is every value and
`range a b` is the set of values `x` with `a ≤ x` and `x ≤ b`. -/
def toSet : FloatInterval α → Set α
  | empty => ∅
  | top => Set.univ
  | range a b => {x | a ≤ x ∧ x ≤ b}

/-- Membership in an abstract interval is membership in its concretization `toSet`. -/
instance : Membership α (FloatInterval α) where
  mem J x := x ∈ toSet J

/-- Concretization of a box of abstract intervals, coordinatewise. -/
def boxSet {d : Nat} (B : Fin d → FloatInterval α) : Set (Fin d → α) := {x | ∀ i, x i ∈ B i}

/-- No value lies in `empty`. -/
@[simp] theorem notMem_empty (x : α) : x ∉ (empty : FloatInterval α) :=
  fun h => h

/-- Every value lies in `top`, NaN included. -/
@[simp] theorem mem_top (x : α) : x ∈ (top : FloatInterval α) := by
  trivial

/-- Membership in `range a b` is the pair of comparisons `a ≤ x` and `x ≤ b`. -/
@[simp] theorem mem_range_iff {x a b : α} :
    x ∈ (range a b : FloatInterval α) ↔ a ≤ x ∧ x ≤ b :=
  Iff.rfl

end Order

/-! ## Values of a binary format -/

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- A binary format has finitely many values, since a value is determined by its interchange
model. -/
instance : Finite Value :=
  Finite.of_injective toModel fun _ _ h => ExecFloat.Binary.toModel_inj.mp h

/-- Enumerating the values makes the interval hulls below finite constructions, so the abstract
operations are exact. -/
instance : Fintype Value := Fintype.ofFinite Value

/-- Only `top` holds a NaN: no range does, since a NaN is unordered. -/
theorem eq_top_of_mem {x : Value} (hx : isNaN x = true) {J : FloatInterval Value} (h : x ∈ J) :
    J = top := by
  cases J with
  | empty => exact absurd h (notMem_empty x)
  | top => rfl
  | range a b => exact absurd (mem_range_iff.1 h).1 (ExecFloat.Binary.not_le_of_isNaN (Or.inr hx))

/-- The point interval of `x`: `range x x`, and `top` at a NaN, which no range holds. -/
def point (x : Value) : FloatInterval Value :=
  if isNaN x then top else range x x

/-- Every value lies in its point interval, NaN included. -/
theorem mem_point (x : Value) : x ∈ point x := by
  cases h : isNaN x
  · have hx : x ≤ x := (ExecFloat.Binary.le_self_iff x).mpr h
    simp only [point, h]
    exact ⟨hx, hx⟩
  · simp only [point, h]
    exact mem_top x

/-- The point box of a vector: `point` in every coordinate. -/
def pointBox {d : Nat} (x : Fin d → Value) : Fin d → FloatInterval Value :=
  fun i => point (x i)

/-- A vector lies in its point box. -/
theorem mem_pointBox {d : Nat} (x : Fin d → Value) : x ∈ boxSet (pointBox x) :=
  fun i => mem_point (x i)

/-! ## Interval hulls -/

/-- Away from NaN, the float order agrees with the order of the extended-real values. -/
theorem le_iff_toEReal_le_of_isNaN_eq_false {x y : Value}
    (hx : isNaN x = false) (hy : isNaN y = false) :
    x ≤ y ↔ Model.toEReal (toModel x) ≤ Model.toEReal (toModel y) := by
  rw [ExecFloat.Binary.le_iff_le_toModel]
  exact Model.Interval.le_iff_toEReal_le_of_isNaN_eq_false (toModel x) (toModel y) hx hy

/-- A nonempty finite set of values has a member whose extended-real value is the least one. -/
theorem exists_chooseMin (s : Finset Value) (hs : s.Nonempty) :
    ∃ x, x ∈ s ∧ Model.toEReal (toModel x) =
      (s.image fun y => Model.toEReal (toModel y)).min' (hs.image _) :=
  Finset.mem_image.mp (Finset.min'_mem _ _)

/-- A nonempty finite set of values has a member whose extended-real value is the greatest one. -/
theorem exists_chooseMax (s : Finset Value) (hs : s.Nonempty) :
    ∃ x, x ∈ s ∧ Model.toEReal (toModel x) =
      (s.image fun y => Model.toEReal (toModel y)).max' (hs.image _) :=
  Finset.mem_image.mp (Finset.max'_mem _ _)

/-- A member of `s` with the least extended-real value. We choose one classically, since distinct
values such as the two zeros share a real value. -/
def chooseMin (s : Finset Value) (hs : s.Nonempty) : Value :=
  Classical.choose (exists_chooseMin s hs)

/-- A member of `s` with the greatest extended-real value, chosen classically. -/
def chooseMax (s : Finset Value) (hs : s.Nonempty) : Value :=
  Classical.choose (exists_chooseMax s hs)

/-- `chooseMin s hs` lies in `s` and has the least extended-real value of `s`. -/
theorem chooseMin_spec (s : Finset Value) (hs : s.Nonempty) :
    chooseMin s hs ∈ s ∧ Model.toEReal (toModel (chooseMin s hs)) =
      (s.image fun y => Model.toEReal (toModel y)).min' (hs.image _) :=
  Classical.choose_spec (exists_chooseMin s hs)

/-- `chooseMax s hs` lies in `s` and has the greatest extended-real value of `s`. -/
theorem chooseMax_spec (s : Finset Value) (hs : s.Nonempty) :
    chooseMax s hs ∈ s ∧ Model.toEReal (toModel (chooseMax s hs)) =
      (s.image fun y => Model.toEReal (toModel y)).max' (hs.image _) :=
  Classical.choose_spec (exists_chooseMax s hs)

/-- When no member of `s` is NaN, `chooseMin s hs ≤ y` for every member `y` of `s`. -/
theorem chooseMin_le_of_mem (s : Finset Value) (hs : s.Nonempty)
    (hn : ∀ z ∈ s, isNaN z = false) {y : Value} (hy : y ∈ s) :
    chooseMin s hs ≤ y := by
  refine (le_iff_toEReal_le_of_isNaN_eq_false (hn _ (chooseMin_spec s hs).1) (hn y hy)).2 ?_
  rw [(chooseMin_spec s hs).2]
  exact Finset.min'_le _ _ (Finset.mem_image_of_mem (fun y => Model.toEReal (toModel y)) hy)

/-- When no member of `s` is NaN, `y ≤ chooseMax s hs` for every member `y` of `s`. -/
theorem le_chooseMax_of_mem (s : Finset Value) (hs : s.Nonempty)
    (hn : ∀ z ∈ s, isNaN z = false) {y : Value} (hy : y ∈ s) :
    y ≤ chooseMax s hs := by
  refine (le_iff_toEReal_le_of_isNaN_eq_false (hn y hy) (hn _ (chooseMax_spec s hs).1)).2 ?_
  rw [(chooseMax_spec s hs).2]
  exact Finset.le_max' _ _ (Finset.mem_image_of_mem (fun y => Model.toEReal (toModel y)) hy)

/-- The interval hull of a finite set of values: `top` when the set contains a NaN, `empty` when
it is empty, otherwise the range from a least to a greatest member. -/
def hull (s : Finset Value) : FloatInterval Value :=
  if _hnan : ∃ x ∈ s, isNaN x = true then
    top
  else if hs : s.Nonempty then
    range (chooseMin s hs) (chooseMax s hs)
  else
    empty

/-- The hull of a finite set of values contains every member of the set. -/
theorem mem_hull_of_mem (s : Finset Value) {x : Value} (hx : x ∈ s) : x ∈ hull s := by
  unfold hull
  by_cases hnan : ∃ z ∈ s, isNaN z = true
  · simp [hnan]
  · have hn : ∀ z ∈ s, isNaN z = false := by
      intro z hz
      by_contra hz'
      exact hnan ⟨z, hz, by simpa using hz'⟩
    have hs : s.Nonempty := ⟨x, hx⟩
    have hmin := chooseMin_le_of_mem s hs hn hx
    have hmax := le_chooseMax_of_mem s hs hn hx
    simp [hnan, hs, hmin, hmax]

/-- The hull of `s` is the least interval containing `s`: it lies in every interval holding every
member of `s`. A NaN member leaves only `top`, the one interval holding NaN. -/
theorem hull_subset {s : Finset Value} {J : FloatInterval Value} (hJ : ∀ x ∈ s, x ∈ J) :
    toSet (hull s) ⊆ toSet J := by
  have hle : ∀ {x y : Value}, x ≤ y → isNaN x = false ∧ isNaN y = false := fun h =>
    ⟨Bool.eq_false_iff.2 fun hn => ExecFloat.Binary.not_le_of_isNaN (Or.inl hn) h,
      Bool.eq_false_iff.2 fun hn => ExecFloat.Binary.not_le_of_isNaN (Or.inr hn) h⟩
  have htrans : ∀ {x y z : Value}, x ≤ y → y ≤ z → x ≤ z := fun hxy hyz => by
    rw [le_iff_toEReal_le_of_isNaN_eq_false (hle hxy).1 (hle hyz).2]
    exact ((le_iff_toEReal_le_of_isNaN_eq_false (hle hxy).1 (hle hxy).2).1 hxy).trans
      ((le_iff_toEReal_le_of_isNaN_eq_false (hle hyz).1 (hle hyz).2).1 hyz)
  by_cases hnan : ∃ z ∈ s, isNaN z = true
  · obtain ⟨z, hz, hzn⟩ := hnan
    rw [eq_top_of_mem hzn (hJ z hz)]
    exact Set.subset_univ _
  · by_cases hs : s.Nonempty
    · rw [hull, dite_eq_right hnan, dite_eq_left hs]
      have hmin := hJ _ (chooseMin_spec s hs).1
      have hmax := hJ _ (chooseMax_spec s hs).1
      cases J with
      | empty => exact absurd hmin (notMem_empty _)
      | top => exact Set.subset_univ _
      | range a b =>
          intro x hx
          obtain ⟨hlo, hhi⟩ := mem_range_iff.1 hx
          exact mem_range_iff.2 ⟨htrans (mem_range_iff.1 hmin).1 hlo,
            htrans hhi (mem_range_iff.1 hmax).2⟩
    · rw [hull, dite_eq_right hnan, dite_eq_right hs]
      exact Set.empty_subset _

/-- The concretization of a box as a `Finset` of vectors. -/
def boxFinset {d : Nat} (B : Fin d → FloatInterval Value) : Finset (Fin d → Value) := by
  classical
  exact Finset.univ.filter (fun x => ∀ i, x i ∈ B i)

/-- Membership in `boxFinset B` is coordinatewise membership in `B`. -/
theorem mem_boxFinset_iff {d : Nat} {B : Fin d → FloatInterval Value} {x : Fin d → Value} :
    x ∈ boxFinset B ↔ ∀ i, x i ∈ B i := by
  classical
  simp [boxFinset]

/-- The interval hull of `h` on a box `B`: the hull of the image of `h` over the finite
concretization `boxFinset B`. -/
def imageHull {d : Nat} (h : (Fin d → Value) → Value) (B : Fin d → FloatInterval Value) :
    FloatInterval Value :=
  hull ((boxFinset B).image h)

/-- `imageHull h B` contains the value of `h` at every member of `boxSet B`, and lies in every
interval that does (`hull_subset`). -/
theorem mem_imageHull {d : Nat} (h : (Fin d → Value) → Value) (B : Fin d → FloatInterval Value)
    {x : Fin d → Value} (hx : x ∈ boxSet B) : h x ∈ imageHull h B :=
  mem_hull_of_mem _ (Finset.mem_image_of_mem h (mem_boxFinset_iff.2 hx))

/-! ## Exact interval images -/

/-- The abstract evaluator `nuInt` computes exact interval images of `g`: on every box `B` with a
member, the values in `nuInt B` are those between a least and a greatest value of `g` on `B`. -/
def ExactIntervalImage {d : Nat} {J : Type} [Membership Value J]
    (g : (Fin d → Value) → Value) (nuInt : (Fin d → J) → J) : Prop :=
  ∀ B : Fin d → J, {x : Fin d → Value | ∀ i, x i ∈ B i}.Nonempty →
    ∃ m M, IsLeast (g '' {x | ∀ i, x i ∈ B i}) m ∧ IsGreatest (g '' {x | ∀ i, x i ∈ B i}) M ∧
      {x : Value | x ∈ nuInt B} = {x | m ≤ x ∧ x ≤ M}

/-- When `h` never returns NaN, `imageHull h` computes exact interval images of `h`: on a box with a
member, `imageHull h B` holds the values between a least and a greatest value of `h` on the box. -/
theorem exactIntervalImage_imageHull {d : Nat} (h : (Fin d → Value) → Value)
    (hnan : ∀ x, isNaN (h x) = false) : ExactIntervalImage h (imageHull h) := by
  intro B hB
  unfold imageHull
  have hmem : ∀ z, z ∈ (boxFinset B).image h ↔ z ∈ h '' boxSet B := by
    intro z
    simp only [Finset.mem_image, Set.mem_image, mem_boxFinset_iff]
    rfl
  generalize (boxFinset B).image h = s at hmem ⊢
  have hs : s.Nonempty := by
    obtain ⟨x0, hx0⟩ := hB
    exact ⟨h x0, (hmem _).2 ⟨x0, hx0, rfl⟩⟩
  have hn : ∀ z ∈ s, isNaN z = false := by
    intro z hz
    obtain ⟨x, -, rfl⟩ := (hmem z).1 hz
    exact hnan x
  have hnoNaN : ¬∃ z ∈ s, isNaN z = true := by
    rintro ⟨z, hz, hz'⟩
    rw [hn z hz] at hz'
    cases hz'
  refine ⟨chooseMin s hs, chooseMax s hs,
    ⟨(hmem _).1 (chooseMin_spec s hs).1, fun y hy => chooseMin_le_of_mem s hs hn ((hmem y).2 hy)⟩,
    ⟨(hmem _).1 (chooseMax_spec s hs).1,
      fun y hy => le_chooseMax_of_mem s hs hn ((hmem y).2 hy)⟩, ?_⟩
  rw [hull, dite_eq_right hnoNaN, dite_eq_left hs]
  rfl

/-- A constant `c` that is not NaN has exact interval images under a constant evaluator whose value
`p` holds exactly the values `x` with `c ≤ x` and `x ≤ c`, in any interval type `J`: for
`FloatInterval` the point `point c` (`mem_range_iff`), for FloatLib's `Interval` the point
`Binary.Interval.point c` (`mem_intervalPoint_iff`). -/
theorem exactIntervalImage_constant {d : Nat} {J : Type} [Membership Value J] (c : Value)
    (hc : isNaN c = false) (p : J) (hp : ∀ x, x ∈ p ↔ c ≤ x ∧ x ≤ c) :
    ExactIntervalImage (d := d) (fun _ => c) (fun _ => p) := by
  intro B hne
  have hcc : c ≤ c := (ExecFloat.Binary.le_self_iff c).mpr hc
  obtain ⟨x0, hx0⟩ := hne
  refine ⟨c, c, ⟨⟨x0, hx0, rfl⟩, ?_⟩, ⟨⟨x0, hx0, rfl⟩, ?_⟩, Set.ext hp⟩
  · rintro _ ⟨_, _, rfl⟩
    exact hcc
  · rintro _ ⟨_, _, rfl⟩
    exact hcc

/-- A value lies in FloatLib's point interval `Binary.Interval.point c` exactly when `c ≤ x` and
`x ≤ c`. -/
theorem mem_intervalPoint_iff {c x : Value} :
    x ∈ ExecFloat.Binary.Interval.point c ↔ c ≤ x ∧ x ≤ c := by
  change Model.Interval.Mem (ExecFloat.Binary.Interval.toModel (ExecFloat.Binary.Interval.point c))
    (toModel x) ↔ (c ≤ x ∧ x ≤ c)
  simp only [ExecFloat.Binary.Interval.toModel_point]
  change (Model.Le (toModel c) (toModel x) ∧ Model.Le (toModel x) (toModel c)) ↔ (c ≤ x ∧ x ≤ c)
  simp only [ExecFloat.Binary.le_iff_le_toModel]

/-- A box of valid FloatLib intervals has a member, its lower corner. -/
theorem box_nonempty_of_valid {d : Nat} {B : Fin d → Interval Value}
    (hB : ∀ i, ExecFloat.Binary.Interval.Valid (B i)) :
    {x : Fin d → Value | ∀ i, x i ∈ B i}.Nonempty := by
  refine ⟨fun i => (B i).lo, ?_⟩
  intro i
  have hv : ExecFloat.Binary.Interval.Valid (B i) := hB i
  have hlo : (B i).lo ≤ (B i).lo :=
    (ExecFloat.Binary.le_self_iff _).mpr (Model.isNaN_eq_false_of_isFinite_eq_true _ hv.1)
  exact And.intro (ExecFloat.Binary.le_iff_le_toModel.mp hlo) hv.2.2

/-! ## Abstract operations -/

/-- The abstract image of a unary operation `g`: the hull of the values of `g` over `A`. -/
def map (g : Value → Value) (A : FloatInterval Value) : FloatInterval Value :=
  imageHull (fun p => g (p 0)) ![A]

/-- `map g A` holds `g x` for every `x` in `A`. -/
theorem mem_map (g : Value → Value) {A : FloatInterval Value} {x : Value} (hx : x ∈ A) :
    g x ∈ map g A :=
  mem_imageHull _ _ (x := ![x]) (Fin.forall_fin_one.2 hx)

/-- The abstract image of a binary operation `g`: the hull of its values over the box `![A, B]`.
For addition and multiplication we take the image rather than combining endpoints, since NaN and
signed zeros make them fail to be monotone. An operand holding no value gives `empty`. -/
def map₂ (g : Value → Value → Value) (A B : FloatInterval Value) : FloatInterval Value :=
  imageHull (fun p => g (p 0) (p 1)) ![A, B]

/-- `map₂ g A B` holds `g x y` for every `x` in `A` and `y` in `B`. -/
theorem mem_map₂ (g : Value → Value → Value) {A B : FloatInterval Value} {x y : Value}
    (hx : x ∈ A) (hy : y ∈ B) : g x y ∈ map₂ g A B :=
  mem_imageHull _ _ (x := ![x, y]) (Fin.forall_fin_two.2 ⟨hx, hy⟩)

/-- Abstract summation: a left fold of the abstract addition from the point interval at `0`. -/
def sum {n : Nat} (ts : Fin n → FloatInterval Value) : FloatInterval Value :=
  (List.finRange n).foldl (fun acc i => map₂ (· + ·) acc (ts i)) (point 0)

/-- When `t i ∈ ts i` for every `i`, the left fold of the float sums of `t` from `0` lies in
`sum ts`. -/
theorem sum_sound {n : Nat} (ts : Fin n → FloatInterval Value) (t : Fin n → Value)
    (ht : ∀ i, t i ∈ ts i) :
    (List.finRange n).foldl (fun acc i => acc + t i) (0 : Value) ∈ sum ts := by
  have hList : ∀ (l : List (Fin n)) (accI : FloatInterval Value) (accV : Value), accV ∈ accI →
      l.foldl (fun acc i => acc + t i) accV ∈ l.foldl (fun acc i => map₂ (· + ·) acc (ts i)) accI
  := by
    intro l
    induction l with
    | nil => exact fun _ _ hacc => hacc
    | cons i l ih => exact fun _ _ hacc => ih _ _ (mem_map₂ _ hacc (ht i))
  exact hList (List.finRange n) (point 0) 0 (mem_point 0)

/-! ## Networks

The abstract layers act on boxes. `Linear.forward` adds the products `W i j * x j` to zero in
increasing `j` (`Tensor.getScalar_contract_matvec`), then the bias, and the abstract layer `linear`
follows the same schedule. -/

/-- The box map `F` soundly abstracts the vector function `f`: on every box `B`, `f x` lies in the
box `F B` for every `x` in `B`. -/
def Sound {d m : Nat} (f : (Fin d → Value) → Fin m → Value)
    (F : (Fin d → FloatInterval Value) → Fin m → FloatInterval Value) : Prop :=
  ∀ B x, x ∈ boxSet B → f x ∈ boxSet (F B)

/-- Sound box maps compose. -/
theorem Sound.comp {d m k : Nat} {f : (Fin d → Value) → Fin m → Value}
    {g : (Fin m → Value) → Fin k → Value}
    {F : (Fin d → FloatInterval Value) → Fin m → FloatInterval Value}
    {G : (Fin m → FloatInterval Value) → Fin k → FloatInterval Value}
    (hg : Sound g G) (hf : Sound f F) : Sound (g ∘ f) (G ∘ F) :=
  fun B x hx => hg (F B) (f x) (hf B x hx)

/-- `map g` in every coordinate soundly abstracts `g` in every coordinate. -/
theorem sound_map (g : Value → Value) {d : Nat} :
    Sound (d := d) (fun x i => g (x i)) (fun B i => map g (B i)) :=
  fun _ _ hx i => mem_map g (hx i)

/-- The abstract linear layer of `l` on the box `B`: `map₂ (· * ·)` with the point weights, then
`sum`, then `map₂ (· + ·)` with the point bias. -/
def linear {d m : Nat} (l : Linear Value d m) (B : Fin d → FloatInterval Value) :
    Fin m → FloatInterval Value :=
  fun i => map₂ (· + ·) (sum fun j => map₂ (· * ·) (point (Tensor.get2 l.weight i j)) (B j))
    (point (l.bias.getScalar i))

/-- `linear l` soundly abstracts `Linear.forward l`, at every weight and bias. -/
theorem sound_linear {d m : Nat} (l : Linear Value d m) :
    Sound (fun x => (Linear.forward l (Tensor.ofFn x)).getScalar) (linear l) := by
  intro B x hx i
  simp only [Linear.forward, Tensor.getScalar_add, Tensor.getScalar_contract_matvec,
    Tensor.getScalar_ofFn]
  exact mem_map₂ _ (sum_sound _ _ fun j => mem_map₂ _ (mem_point _) (hx j)) (mem_point _)

/-- The abstract two-layer ReLU network: `linear l1`, `map relu` in every coordinate, then
`linear l2`. -/
def mlp {d h m : Nat} (l1 : Linear Value d h) (l2 : Linear Value h m)
    (B : Fin d → FloatInterval Value) : Fin m → FloatInterval Value :=
  linear l2 fun i => map relu (linear l1 B i)

/-- `mlp l1 l2` soundly abstracts `MLP.forward l1 l2`. -/
theorem sound_mlp {d h m : Nat} (l1 : Linear Value d h) (l2 : Linear Value h m) :
    Sound (fun x => (MLP.forward l1 l2 (Tensor.ofFn x)).getScalar) (mlp l1 l2) := by
  intro B x hx
  have hr : Tensor.relu (Linear.forward l1 (Tensor.ofFn x)) =
      Tensor.ofFn fun i => relu ((Linear.forward l1 (Tensor.ofFn x)).getScalar i) := by
    rw [← Tensor.ofFn_getScalar (Tensor.relu _)]
    congr 1
    funext i
    rw [Tensor.relu, Tensor.getScalar_map]
  have h := ((sound_linear l2).comp ((sound_map relu).comp (sound_linear l1))) B x hx
  simp only [MLP.forward, hr]
  exact h

/-- The image of `boxSet B` under the two-layer ReLU network `UniversalApproximation.mlpEval l1 l2`
lies in `toSet (mlp l1 l2 B 0)`, at every weight and bias. Only `top` contains NaN
(`eq_top_of_mem`), so this covers NaN outputs as well. -/
theorem image_mlpEval_subset {d h : Nat} (l1 : Linear Value d h) (l2 : Linear Value h 1)
    (B : Fin d → FloatInterval Value) :
    (fun x => UniversalApproximation.mlpEval l1 l2 (Tensor.ofFn x)) '' boxSet B ⊆
      toSet (mlp l1 l2 B 0) := by
  rintro _ ⟨x, hx, rfl⟩
  exact sound_mlp l1 l2 B x hx 0

end FloatInterval

end

end TorchLean
