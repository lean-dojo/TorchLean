/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Recovery
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.Layers.Attention
public import TorchLean.Tensor.Layers.Attention.Order
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ReduceOrder
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension

/-!
# Scaled products for `roundoff`

`Attention.scaledProductsSlice`, the kernel that `Attention.scaledProducts` reads at every
batch slice, adds matrix products in checked arithmetic. When an operation loses range or a
nonzero term is absorbed, it replays the exact rational coefficients of the whole contraction,
the scale included, and rounds once (`Attention.replayProducts?`). The analysis reads the
ordinary schedule through its loops, and the theorems here read a successful replay of a nonempty
sum of products. At finite inputs, a finite replay is the exact scaled sum of the products of the
inputs' values rounded once, stated absolutely and as a mixed error. The exact sum is written in
the grouping of the ordinary schedule (each product from zero, then the products in order), so
both branches have the same reference.

In an order other than the left fold (`Attention.scaledMatmul.products`), an entry is
`Attention.scaledMatmul.slice` on the batch slices at its batch coordinate
(`Attention.scaledMatmul.products_apply`, a `roundoff_read`). Its
ordinary schedule folds the checked products with `Attention.checkedAdd` in the order, and the
computed value of that fold is the order's sum of the products' values (`checkedAdd_fold_fst`),
which the sum rules of `Tensor.ReduceOrder` bound against the left fold. A replay is that of the
left fold, so in an order that covers the entries both branches have the same reference.

Native `Float32` entries replay through the same coefficients. At entries of finite import, a
replay whose import is finite imports as the exact scaled sum of the imports' values rounded once
to binary32 (`abs_ofFloat32_replayProducts_sub_le`), and the computed value of a native checked fold
in an order is the order's sum (`checkedAdd_fold_fst_float32`). The running sums of the encoded
coefficients and their real values are shown once for any carrier whose finite values encode as
their rationals (`foldl_encode_groups`, `cast_productSum`); the configured and the native rules
read them at their encodings.

The attention value and multiplier cotangents replay in the same way a contraction whose terms also
carry pointwise factors (`TorchLean.Attention.replayWeightedValues?`,
`TorchLean.Attention.replayWeightedProducts?`). At finite entries, their finite replays are the
exact sums rounded once, and at native entries of finite import a replay of finite import imports
as the exact sum of the imports' values rounded once to binary32
(`abs_ofFloat32_replayWeightedValues_sub_le`, `abs_ofFloat32_replayWeightedProducts_sub_le`).
Their running sums and real values are shown for any carrier too (`foldl_encode_triples`,
`cast_weightedValueSum`, `cast_weightedProductSum`).
-/

public section

namespace TorchLean.Attention

/-- An entry of `scaledMatmul.products` is the entry of `scaledMatmul.slice` on the batch slices
at its batch coordinate. -/
theorem scaledMatmul.products_apply {α : Type} [Storage α] [Context α]
    (order : Tensor.ReduceOrder) {batch : Shape} {m n p : Nat} (a : Tensor α (batch ++ [m, n]))
    (b : Tensor α (batch ++ [n, p])) (scale : α) (c : (batch ++ [m, p]).Coord) :
    scaledMatmul.products order a b scale c =
      let split := Shape.Coord.appendEquiv batch [m, p] c
      scaledMatmul.slice order (a.batchSlice split.1) (b.batchSlice split.1) scale split.2 :=
  Tensor.batchwise_apply (shapes := Sum.elim (fun _ : Unit => [m, n]) fun _ : Unit => [n, p])
    (fun inputs => scaledMatmul.products order (inputs (.inl ())) (inputs (.inr ())) scale)
    (fun _ => rfl) (fun | .inl _ => a | .inr _ => b) c

attribute [roundoff_read] scaledMatmul.products_apply

end TorchLean.Attention

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open TorchLean.Numeric
open ExecFloat.Binary (toReal toRat? isFinite)
open Tensor (get2)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- A fold whose step sends each scalar `total` and index `i` to the scalar `f total i` sends a
scalar to the scalar of the rational fold of `f`. -/
private theorem foldl_scalar {ι : Type} (indices : List ι)
    (step : Option (CoefficientTree 0) → ι → Option (CoefficientTree 0))
    (f : ℚ → ι → ℚ) (h : ∀ total i, step (some (.scalar total)) i = some (.scalar (f total i)))
    (initial : ℚ) :
    indices.foldl step (some (.scalar initial)) = some (.scalar (indices.foldl f initial)) := by
  induction indices generalizing initial with
  | nil => rfl
  | cons i rest ih => simp only [List.foldl_cons, h, ih]

/-- A running sum of products whose factors encode as the scalars of their rationals `rat` is the
encoding of the rational running sum. -/
private theorem foldl_encode_products {α ι : Type} (encode : α → Option (CoefficientTree 0))
    (rat : α → ℚ) (indices : List ι) (x y : ι → α)
    (hx : ∀ i, encode (x i) = some (.scalar (rat (x i))))
    (hy : ∀ i, encode (y i) = some (.scalar (rat (y i)))) (initial : ℚ) :
    indices.foldl (fun accumulated i => do
        let total ← accumulated
        let a ← encode (x i)
        let b ← encode (y i)
        pure (CoefficientTree.add total (CoefficientTree.mul a b)))
      (some (.scalar initial) : Option (CoefficientTree 0)) =
      some (.scalar (indices.foldl (fun total i => total + rat (x i) * rat (y i)) initial)) :=
  foldl_scalar indices _ _ (fun _ i => by simp only [hx i, hy i]; rfl) initial

/-- The running sum over groups of the running sums of products of `scaledProductsSlice`'s
coefficients, at entries that encode as the scalars of their rationals `rat`, is the encoding of
the rational running sum. -/
private theorem foldl_encode_groups {α : Type} [Storage α] {m n p groups : Nat}
    (encode : α → Option (CoefficientTree 0)) (rat : α → ℚ)
    (left : Fin groups → Tensor α [m, n]) (right : Fin groups → Tensor α [n, p]) (row : Fin m)
    (column : Fin p)
    (hleft : ∀ group index,
      encode (get2 (left group) row index) = some (.scalar (rat (get2 (left group) row index))))
    (hright : ∀ group index, encode (get2 (right group) index column) =
      some (.scalar (rat (get2 (right group) index column))))
    (groupList : List (Fin groups)) (initial : ℚ) :
    groupList.foldl (fun accumulated group => do
        let initial ← accumulated
        (List.finRange n).foldl (fun accumulated index => do
          let total ← accumulated
          let a ← encode (get2 (left group) row index)
          let b ← encode (get2 (right group) index column)
          pure (CoefficientTree.add total (CoefficientTree.mul a b))) (some initial))
      (some (.scalar initial) : Option (CoefficientTree 0)) =
      some (.scalar (groupList.foldl (fun total group =>
        (List.finRange n).foldl (fun total index =>
          total + rat (get2 (left group) row index) * rat (get2 (right group) index column)) total)
        initial)) := by
  induction groupList generalizing initial with
  | nil => rfl
  | cons group rest ih =>
      have inner := foldl_encode_products encode rat (List.finRange n)
        (fun index => get2 (left group) row index) (fun index => get2 (right group) index column)
        (hleft group) (hright group)
      simp only [Option.bind_eq_bind] at inner ih
      simp only [List.foldl_cons, Option.bind_eq_bind, Option.bind_some, inner]
      exact ih _

/-- The real value of the rational running sum of a nonempty scaled contraction, in the grouping
of the ordinary schedule, at entries whose rationals `rat` have the real values `real`. -/
private theorem cast_productSum {α : Type} [Storage α] {m n p groups : Nat} (rat : α → ℚ)
    (real : α → ℝ) (hcast : ∀ x, (rat x : ℝ) = real x)
    (left : Fin (groups + 1) → Tensor α [m, n]) (right : Fin (groups + 1) → Tensor α [n, p])
    (scale : α) (row : Fin m) (column : Fin p) (zero : ℚ) (hzero : (zero : ℝ) = 0) :
    (((List.finRange (groups + 1)).foldl (fun total group =>
        (List.finRange n).foldl (fun total index =>
          total + rat (get2 (left group) row index) * rat (get2 (right group) index column)) total)
          zero * rat scale : ℚ) : ℝ) =
      (List.finRange groups).foldl
          (fun total group => total + (List.finRange n).foldl (fun total index =>
            total + real (get2 (left group.succ) row index) *
              real (get2 (right group.succ) index column)) 0)
          ((List.finRange n).foldl (fun total index =>
            total + real (get2 (left 0) row index) * real (get2 (right 0) index column)) 0) *
        real scale := by
  have inner : ∀ group (initial : ℚ), (((List.finRange n).foldl (fun total index =>
      total + rat (get2 (left group) row index) * rat (get2 (right group) index column))
        initial : ℚ) : ℝ) =
        (initial : ℝ) + (List.finRange n).foldl (fun total index =>
          total + real (get2 (left group) row index) * real (get2 (right group) index column))
          0 := by
    intro group initial
    rw [← List.foldl_map, ← List.foldl_hom (Rat.cast : ℚ → ℝ) (g₂ := fun (x : ℝ) (y : ℚ) => x + y)
      fun x y => (Rat.cast_add x y).symm, ← add_zero (initial : ℝ), ← List.foldl_map,
      List.foldl_assoc]
    simp only [List.foldl_map, add_zero, Rat.cast_mul, hcast]
  have outer : ∀ (groupList : List (Fin (groups + 1))) (initial : ℚ),
      ((groupList.foldl (fun total group => (List.finRange n).foldl (fun total index =>
        total + rat (get2 (left group) row index) * rat (get2 (right group) index column)) total)
          initial : ℚ) : ℝ) =
        groupList.foldl (fun total group => total + (List.finRange n).foldl (fun total index =>
          total + real (get2 (left group) row index) * real (get2 (right group) index column)) 0)
          (initial : ℝ) := by
    intro groupList
    induction groupList with
    | nil => intro initial; rfl
    | cons group rest ih => intro initial; rw [List.foldl_cons, List.foldl_cons, ih, inner]
  rw [Rat.cast_mul, outer, List.finRange_succ, List.foldl_cons, List.foldl_map, hzero, hcast,
    zero_add]

/-- At finite inputs the coefficient of a scaled contraction is the rational running sum of the
products of the inputs' values, scaled. -/
private theorem productCoefficients_eq [Storage Value] {m n p groups : Nat}
    (left : Fin groups → Tensor Value [m, n]) (right : Fin groups → Tensor Value [n, p])
    (scale : Value) (row : Fin m) (column : Fin p)
    (hleft : ∀ group index, isFinite (get2 (left group) row index) = true)
    (hright : ∀ group index,
      isFinite (get2 (right group) index column) = true)
    (hscale : isFinite scale = true) :
    Attention.productCoefficients? left right scale row column =
      some (Coefficients.scalar ((List.finRange groups).foldl (fun total group =>
        (List.finRange n).foldl (fun total index =>
          total + (toRat? (get2 (left group) row index)).getD 0 *
            (toRat? (get2 (right group) index column)).getD 0) total)
          ((toRat? (0 : Value)).getD 0) *
        (toRat? scale).getD 0)) := by
  have outer := foldl_encode_groups (QuotientArithmetic.encode (α := Value))
    (fun x => (toRat? x).getD 0) left right row column
    (fun group index => configured_encode_of_isFinite (hleft group index))
    (fun group index => configured_encode_of_isFinite (hright group index)) (List.finRange groups)
  have zero := configured_encode_of_isFinite (format := format) (plan := plan) (code := code)
    (ExecFloat.Binary.isFinite_zero (format := format) (plan := plan) (code := code))
  unfold Attention.productCoefficients?
  simp only [configured_encode_of_isFinite hscale, zero, Option.bind_eq_bind, Option.bind_some]
  simp only [Option.bind_eq_bind] at outer
  erw [outer]
  rfl

/-- A finite replayed coefficient `q` is `q` rounded once, also when a zero coefficient keeps the
ordinary zero's sign. -/
private theorem toReal_replaySelect (q : ℚ) (ordinary : Value) (hformat : format.isIEEE = true)
    (hfinite : isFinite (if (q == 0 && ordinary == 0) = true then
      QuotientArithmetic.copyPrimal ordinary (ExecFloat.Binary.ofModel (Model.ofRat format q))
      else ExecFloat.Binary.ofModel (Model.ofRat format q) : Value) = true) :
    toReal (if (q == 0 && ordinary == 0) = true then
      QuotientArithmetic.copyPrimal ordinary (ExecFloat.Binary.ofModel (Model.ofRat format q))
      else ExecFloat.Binary.ofModel (Model.ofRat format q) : Value) =
      Model.roundAt format q := by
  by_cases zero : (q == 0 && ordinary == 0) = true
  · rw [ite_eq_left zero]
    obtain ⟨equal, ordinaryZero⟩ := Bool.and_eq_true_iff.mp zero
    rw [beq_iff_eq.mp equal, Rat.cast_zero, Model.roundAt_zero]
    exact (ExecFloat.Binary.beq_zero_iff.mp ordinaryZero).2
  · rw [ite_eq_right zero] at hfinite ⊢
    simp only [isFinite, toReal, ExecFloat.Binary.toModel_ofModel] at hfinite ⊢
    exact Model.toReal_ofRat_eq_roundAt _ hformat hfinite

/-- Over checked arithmetic whose checked sum computes `add`, the computed value of a checked fold
in an order is the order's fold of `add` over the computed values. -/
theorem checkedAdd_fold_fst_of {α : Type} [Context α] (add : α → α → α)
    (hadd : ∀ x y : α, (QuotientArithmetic.addWithFlags x y).1 = add x y)
    (order : Tensor.ReduceOrder) (n : Nat) (start : α × Nat) (value : Fin n → α × Nat) :
    (order.fold n Attention.checkedAdd start value).1 =
      order.fold n add start.1 fun i => (value i).1 :=
  (Tensor.ReduceOrder.map_fold_of_forall (p := fun _ => True) (step := Attention.checkedAdd)
    (step' := add) order n Prod.fst (fun _ _ _ _ => trivial)
    (fun ⟨_, _⟩ ⟨_, _⟩ _ _ => hadd _ _) start value trivial fun _ => trivial).2

section Ordered

variable [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
  [cap : ExecFloat.Add (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.add]

/-- The computed value of a checked fold in an order is the order's sum of the computed values. -/
@[roundoff_rule]
theorem checkedAdd_fold_fst (order : Tensor.ReduceOrder) (n : Nat) (start : Value × Nat)
    (value : Fin n → Value × Nat) :
    (order.fold n Attention.checkedAdd start value).1 =
      order.fold n (· + ·) start.1 fun i => (value i).1 :=
  checkedAdd_fold_fst_of (· + ·) configured_addWithFlags_fst order n start value

end Ordered

/-- At finite inputs, a finite replay of a nonempty scaled contraction is its exact value rounded
once: the scaled sum of the products of the inputs' values. -/
theorem toReal_replayProducts [Storage Value] {m n p groups : Nat}
    (left : Fin (groups + 1) → Tensor Value [m, n])
    (right : Fin (groups + 1) → Tensor Value [n, p]) (scale ordinary : Value) (row : Fin m)
    (column : Fin p) (hformat : format.isIEEE = true)
    (hleft : ∀ group index, isFinite (get2 (left group) row index) = true)
    (hright : ∀ group index, isFinite (get2 (right group) index column) = true)
    (hscale : isFinite scale = true)
    (found : (Attention.replayProducts? left right scale ordinary row column).isSome)
    (hresult : isFinite ((Attention.replayProducts? left right scale ordinary row column).get
      found) = true) :
    toReal ((Attention.replayProducts? left right scale ordinary row column).get found) =
      Model.roundAt format ((List.finRange groups).foldl
          (fun total group => total + (List.finRange n).foldl (fun total index =>
            total + toReal (get2 (left group.succ) row index) *
              toReal (get2 (right group.succ) index column)) 0)
          ((List.finRange n).foldl (fun total index =>
            total + toReal (get2 (left 0) row index) * toReal (get2 (right 0) index column)) 0) *
        toReal scale) := by
  rw [Option.get_eq_getD (fallback := ordinary)] at hresult ⊢
  rw [← cast_productSum (fun x => (toRat? x).getD 0) toReal cast_toRat_eq_toReal left right scale
    row column ((toRat? (0 : Value)).getD 0)
    (by rw [cast_toRat_eq_toReal, ExecFloat.Binary.toReal_zero])]
  unfold Attention.replayProducts? at hresult ⊢
  rw [productCoefficients_eq left right scale row column hleft hright hscale] at hresult ⊢
  dsimp only at hresult ⊢
  simp only [Option.bind_eq_bind, Option.bind_some] at hresult ⊢
  erw [configured_decode] at hresult ⊢
  simp only [Option.bind_some, Option.pure_def, Option.getD_some,
    CoefficientTree.primal] at hresult ⊢
  exact toReal_replaySelect _ ordinary hformat hresult

/-- The absolute form of `toReal_replayProducts`. -/
@[roundoff_rule]
theorem abs_replayProducts_sub_le [Storage Value] {m n p groups : Nat}
    (left : Fin (groups + 1) → Tensor Value [m, n])
    (right : Fin (groups + 1) → Tensor Value [n, p]) (scale ordinary : Value) (row : Fin m)
    (column : Fin p) (hformat : format.isIEEE = true)
    (hleft : ∀ group index, isFinite (get2 (left group) row index) = true)
    (hright : ∀ group index, isFinite (get2 (right group) index column) = true)
    (hscale : isFinite scale = true)
    (found : (Attention.replayProducts? left right scale ordinary row column).isSome)
    (hresult : isFinite ((Attention.replayProducts? left right scale ordinary row column).get
      found) = true) :
    |toReal ((Attention.replayProducts? left right scale ordinary row column).get found) -
        ((List.finRange groups).foldl
          (fun total group => total + (List.finRange n).foldl (fun total index =>
            total + toReal (get2 (left group.succ) row index) *
              toReal (get2 (right group.succ) index column)) 0)
          ((List.finRange n).foldl (fun total index =>
            total + toReal (get2 (left 0) row index) * toReal (get2 (right 0) index column)) 0) *
        toReal scale)| ≤
      Model.halfUlpAt format ((List.finRange groups).foldl
          (fun total group => total + (List.finRange n).foldl (fun total index =>
            total + toReal (get2 (left group.succ) row index) *
              toReal (get2 (right group.succ) index column)) 0)
          ((List.finRange n).foldl (fun total index =>
            total + toReal (get2 (left 0) row index) * toReal (get2 (right 0) index column)) 0) *
        toReal scale) := by
  rw [toReal_replayProducts left right scale ordinary row column hformat hleft hright hscale
    found hresult]
  exact Model.abs_roundAt_sub_le _ _

/-- The mixed form of `toReal_replayProducts`: one rounding. -/
@[roundoff_rule]
theorem mixedError_replayProducts [Storage Value] {m n p groups : Nat}
    (left : Fin (groups + 1) → Tensor Value [m, n])
    (right : Fin (groups + 1) → Tensor Value [n, p]) (scale ordinary : Value) (row : Fin m)
    (column : Fin p) (hformat : format.isIEEE = true)
    (hleft : ∀ group index, isFinite (get2 (left group) row index) = true)
    (hright : ∀ group index, isFinite (get2 (right group) index column) = true)
    (hscale : isFinite scale = true)
    (found : (Attention.replayProducts? left right scale ordinary row column).isSome)
    (hresult : isFinite ((Attention.replayProducts? left right scale ordinary row column).get
      found) = true) :
    MixedError
      (toReal ((Attention.replayProducts? left right scale ordinary row column).get found))
      ((List.finRange groups).foldl
          (fun total group => total + (List.finRange n).foldl (fun total index =>
            total + toReal (get2 (left group.succ) row index) *
              toReal (get2 (right group.succ) index column)) 0)
          ((List.finRange n).foldl (fun total index =>
            total + toReal (get2 (left 0) row index) * toReal (get2 (right 0) index column)) 0) *
        toReal scale)
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| toReal_replayProducts left right scale
    ordinary row column hformat hleft hright hscale found hresult

/-- A running sum of triple products whose factors encode as the scalars of their rationals `rat` is
the encoding of the rational running sum. -/
private theorem foldl_encode_triples {α ι : Type} (encode : α → Option (CoefficientTree 0))
    (rat : α → ℚ) (indices : List ι) (x y z : ι → α)
    (hx : ∀ i, encode (x i) = some (.scalar (rat (x i))))
    (hy : ∀ i, encode (y i) = some (.scalar (rat (y i))))
    (hz : ∀ i, encode (z i) = some (.scalar (rat (z i)))) (initial : ℚ) :
    indices.foldl (fun accumulated i => do
        let total ← accumulated
        let a ← encode (x i)
        let b ← encode (y i)
        let c ← encode (z i)
        pure (CoefficientTree.add total
          (CoefficientTree.mul (CoefficientTree.mul a b) c)))
      (some (.scalar initial) : Option (CoefficientTree 0)) =
      some (.scalar (indices.foldl (fun total i =>
        total + rat (x i) * rat (y i) * rat (z i)) initial)) :=
  foldl_scalar indices _ _ (fun _ i => by simp only [hx i, hy i, hz i]; rfl) initial

/-- The real value of the rational running sum of a weighted contraction, times the unit scale and
the factor, at entries whose rationals `rat` have the real values `real`. -/
private theorem cast_weightedProductSum {α : Type} [Storage α] {m n p : Nat} (rat : α → ℚ)
    (real : α → ℝ) (hcast : ∀ x, (rat x : ℝ) = real x) (left : Tensor α [m, n])
    (right : Tensor α [n, p]) (factor : Tensor α [m, p]) (row : Fin m) (column : Fin p)
    (zero one : ℚ) (hzero : (zero : ℝ) = 0) (hone : (one : ℝ) = 1) :
    (((List.finRange n).foldl (fun total index =>
          total + rat (get2 left row index) * rat (get2 right index column)) zero *
        one * rat (get2 factor row column) : ℚ) : ℝ) =
      (List.finRange n).foldl (fun total index =>
          total + real (get2 left row index) * real (get2 right index column)) 0 *
        real (get2 factor row column) := by
  rw [Rat.cast_mul, Rat.cast_mul, ← List.foldl_map,
    ← List.foldl_hom (Rat.cast : ℚ → ℝ) (g₂ := fun (x : ℝ) (y : ℚ) => x + y)
      fun x y => (Rat.cast_add x y).symm, List.foldl_map]
  simp only [Rat.cast_mul, hcast, hzero, hone, mul_one]

/-- The real value of the rational running sum of a transposed value-gradient contraction at
entries whose rationals `rat` have the real values `real`. -/
private theorem cast_weightedValueSum {α : Type} [Storage α] {rows keys width : Nat}
    (rat : α → ℚ) (real : α → ℝ) (hcast : ∀ x, (rat x : ℝ) = real x)
    (weights multiplier : Tensor α [rows, keys]) (gradient : Tensor α [rows, width])
    (key : Fin keys) (column : Fin width) (zero : ℚ) (hzero : (zero : ℝ) = 0) :
    (((List.finRange rows).foldl (fun total row =>
        total + rat (get2 weights row key) * rat (get2 multiplier row key) *
          rat (get2 gradient row column)) zero : ℚ) : ℝ) =
      (List.finRange rows).foldl (fun total row =>
        total + real (get2 weights row key) * real (get2 multiplier row key) *
          real (get2 gradient row column)) 0 := by
  rw [← List.foldl_map, ← List.foldl_hom (Rat.cast : ℚ → ℝ) (g₂ := fun (x : ℝ) (y : ℚ) => x + y)
    fun x y => (Rat.cast_add x y).symm, List.foldl_map]
  simp only [Rat.cast_mul, hcast, hzero]

/-- At finite entries the coefficient of a weighted contraction is the rational running sum of the
products of the entries' values, times the unit scale and the factor. -/
private theorem weightedProductCoefficients_eq [Storage Value] {m n p : Nat}
    (left : Tensor Value [m, n]) (right : Tensor Value [n, p]) (factor : Tensor Value [m, p])
    (row : Fin m) (column : Fin p) (hformat : format.isIEEE = true)
    (hleft : ∀ index, isFinite (get2 left row index) = true)
    (hright : ∀ index, isFinite (get2 right index column) = true)
    (hfactor : isFinite (get2 factor row column) = true) :
    Attention.weightedProductCoefficients? left right factor row column =
      some (Coefficients.scalar ((List.finRange n).foldl (fun total index =>
          total + (toRat? (get2 left row index)).getD 0 *
            (toRat? (get2 right index column)).getD 0) ((toRat? (0 : Value)).getD 0) *
        (toRat? (1 : Value)).getD 0 * (toRat? (get2 factor row column)).getD 0)) := by
  have zero := configured_encode_of_isFinite (format := format) (plan := plan) (code := code)
    (ExecFloat.Binary.isFinite_zero (format := format) (plan := plan) (code := code))
  have one := configured_encode_of_isFinite (format := format) (plan := plan) (code := code)
    (ExecFloat.Binary.isFinite_one (format := format) (plan := plan) (code := code) hformat)
  have inner := foldl_encode_products (QuotientArithmetic.encode (α := Value))
    (fun x => (toRat? x).getD 0) (List.finRange n) (fun index => get2 left row index)
    (fun index => get2 right index column)
    (fun index => configured_encode_of_isFinite (hleft index))
    (fun index => configured_encode_of_isFinite (hright index)) ((toRat? (0 : Value)).getD 0)
  unfold Attention.weightedProductCoefficients? Attention.productCoefficients?
  simp only [one, zero, configured_encode_of_isFinite hfactor, Option.bind_eq_bind,
    Option.bind_some, List.finRange_succ, List.finRange_zero, List.map_nil, List.foldl_cons,
    List.foldl_nil] at inner ⊢
  erw [inner]
  rfl

/-- At finite entries the coefficient of a transposed value-gradient contraction is the rational
running sum of the products of the entries' values. -/
private theorem weightedValueCoefficients_eq [Storage Value] {rows keys width : Nat}
    (weights multiplier : Tensor Value [rows, keys]) (gradient : Tensor Value [rows, width])
    (key : Fin keys) (column : Fin width)
    (hweights : ∀ row, isFinite (get2 weights row key) = true)
    (hmultiplier : ∀ row, isFinite (get2 multiplier row key) = true)
    (hgradient : ∀ row, isFinite (get2 gradient row column) = true) :
    Attention.weightedValueCoefficients? weights multiplier gradient key column =
      some (Coefficients.scalar ((List.finRange rows).foldl (fun total row =>
        total + (toRat? (get2 weights row key)).getD 0 *
          (toRat? (get2 multiplier row key)).getD 0 * (toRat? (get2 gradient row column)).getD 0)
        ((toRat? (0 : Value)).getD 0))) := by
  have zero := configured_encode_of_isFinite (format := format) (plan := plan) (code := code)
    (ExecFloat.Binary.isFinite_zero (format := format) (plan := plan) (code := code))
  have folded := foldl_encode_triples (QuotientArithmetic.encode (α := Value))
    (fun x => (toRat? x).getD 0) (List.finRange rows) (fun row => get2 weights row key)
    (fun row => get2 multiplier row key) (fun row => get2 gradient row column)
    (fun row => configured_encode_of_isFinite (hweights row))
    (fun row => configured_encode_of_isFinite (hmultiplier row))
    (fun row => configured_encode_of_isFinite (hgradient row)) ((toRat? (0 : Value)).getD 0)
  unfold Attention.weightedValueCoefficients?
  simp only [zero, Option.bind_eq_bind, Option.bind_some] at folded ⊢
  erw [folded]

/-- At finite entries, a finite replay of a weighted contraction is its exact value rounded once:
the sum of the products of the entries' values, times the factor. -/
theorem toReal_replayWeightedProducts [Storage Value] {m n p : Nat}
    (left : Tensor Value [m, n]) (right : Tensor Value [n, p]) (factor : Tensor Value [m, p])
    (ordinary : Value) (row : Fin m) (column : Fin p) (hformat : format.isIEEE = true)
    (hleft : ∀ index, isFinite (get2 left row index) = true)
    (hright : ∀ index, isFinite (get2 right index column) = true)
    (hfactor : isFinite (get2 factor row column) = true)
    (found : (Attention.replayWeightedProducts? left right factor ordinary row column).isSome)
    (hresult : isFinite ((Attention.replayWeightedProducts? left right factor ordinary row
      column).get found) = true) :
    toReal ((Attention.replayWeightedProducts? left right factor ordinary row column).get
        found) =
      Model.roundAt format ((List.finRange n).foldl (fun total index =>
          total + toReal (get2 left row index) * toReal (get2 right index column)) 0 *
        toReal (get2 factor row column)) := by
  rw [Option.get_eq_getD (fallback := ordinary)] at hresult ⊢
  rw [← cast_weightedProductSum (fun x => (toRat? x).getD 0) toReal cast_toRat_eq_toReal left right
    factor row column ((toRat? (0 : Value)).getD 0) ((toRat? (1 : Value)).getD 0)
    (by rw [cast_toRat_eq_toReal, ExecFloat.Binary.toReal_zero])
    (by rw [cast_toRat_eq_toReal, ExecFloat.Binary.toReal_one (hformat := hformat)])]
  unfold Attention.replayWeightedProducts? at hresult ⊢
  rw [weightedProductCoefficients_eq left right factor row column hformat hleft hright hfactor]
    at hresult ⊢
  dsimp only at hresult ⊢
  simp only [Option.bind_eq_bind, Option.bind_some] at hresult ⊢
  erw [configured_decode] at hresult ⊢
  simp only [Option.bind_some, Option.pure_def, Option.getD_some,
    CoefficientTree.primal] at hresult ⊢
  exact toReal_replaySelect _ ordinary hformat hresult

/-- At finite entries, a finite replay of a transposed value-gradient contraction is its exact
value rounded once: the sum of the products of both factors and the gradient entries. -/
theorem toReal_replayWeightedValues [Storage Value] {rows keys width : Nat}
    (weights multiplier : Tensor Value [rows, keys]) (gradient : Tensor Value [rows, width])
    (ordinary : Value) (key : Fin keys) (column : Fin width) (hformat : format.isIEEE = true)
    (hweights : ∀ row, isFinite (get2 weights row key) = true)
    (hmultiplier : ∀ row, isFinite (get2 multiplier row key) = true)
    (hgradient : ∀ row, isFinite (get2 gradient row column) = true)
    (found : (Attention.replayWeightedValues? weights multiplier gradient ordinary key
      column).isSome)
    (hresult : isFinite ((Attention.replayWeightedValues? weights multiplier gradient ordinary
      key column).get found) = true) :
    toReal ((Attention.replayWeightedValues? weights multiplier gradient ordinary key
        column).get found) =
      Model.roundAt format ((List.finRange rows).foldl (fun total row =>
        total + toReal (get2 weights row key) * toReal (get2 multiplier row key) *
          toReal (get2 gradient row column)) 0) := by
  rw [Option.get_eq_getD (fallback := ordinary)] at hresult ⊢
  rw [← cast_weightedValueSum (fun x => (toRat? x).getD 0) toReal cast_toRat_eq_toReal weights
    multiplier gradient key column ((toRat? (0 : Value)).getD 0)
    (by rw [cast_toRat_eq_toReal, ExecFloat.Binary.toReal_zero])]
  unfold Attention.replayWeightedValues? at hresult ⊢
  rw [weightedValueCoefficients_eq weights multiplier gradient key column hweights hmultiplier
    hgradient] at hresult ⊢
  dsimp only at hresult ⊢
  simp only [Option.bind_eq_bind, Option.bind_some] at hresult ⊢
  erw [configured_decode] at hresult ⊢
  simp only [Option.bind_some, Option.pure_def, Option.getD_some,
    CoefficientTree.primal] at hresult ⊢
  exact toReal_replaySelect _ ordinary hformat hresult

/-- The absolute form of `toReal_replayWeightedProducts`. -/
@[roundoff_rule]
theorem abs_replayWeightedProducts_sub_le [Storage Value] {m n p : Nat}
    (left : Tensor Value [m, n]) (right : Tensor Value [n, p]) (factor : Tensor Value [m, p])
    (ordinary : Value) (row : Fin m) (column : Fin p) (hformat : format.isIEEE = true)
    (hleft : ∀ index, isFinite (get2 left row index) = true)
    (hright : ∀ index, isFinite (get2 right index column) = true)
    (hfactor : isFinite (get2 factor row column) = true)
    (found : (Attention.replayWeightedProducts? left right factor ordinary row column).isSome)
    (hresult : isFinite ((Attention.replayWeightedProducts? left right factor ordinary row
      column).get found) = true) :
    |toReal ((Attention.replayWeightedProducts? left right factor ordinary row column).get
        found) -
        ((List.finRange n).foldl (fun total index =>
          total + toReal (get2 left row index) * toReal (get2 right index column)) 0 *
        toReal (get2 factor row column))| ≤
      Model.halfUlpAt format ((List.finRange n).foldl (fun total index =>
          total + toReal (get2 left row index) * toReal (get2 right index column)) 0 *
        toReal (get2 factor row column)) := by
  rw [toReal_replayWeightedProducts left right factor ordinary row column hformat hleft hright
    hfactor found hresult]
  exact Model.abs_roundAt_sub_le _ _

/-- The mixed form of `toReal_replayWeightedProducts`: one rounding. -/
@[roundoff_rule]
theorem mixedError_replayWeightedProducts [Storage Value] {m n p : Nat}
    (left : Tensor Value [m, n]) (right : Tensor Value [n, p]) (factor : Tensor Value [m, p])
    (ordinary : Value) (row : Fin m) (column : Fin p) (hformat : format.isIEEE = true)
    (hleft : ∀ index, isFinite (get2 left row index) = true)
    (hright : ∀ index, isFinite (get2 right index column) = true)
    (hfactor : isFinite (get2 factor row column) = true)
    (found : (Attention.replayWeightedProducts? left right factor ordinary row column).isSome)
    (hresult : isFinite ((Attention.replayWeightedProducts? left right factor ordinary row
      column).get found) = true) :
    MixedError
      (toReal ((Attention.replayWeightedProducts? left right factor ordinary row column).get
        found))
      ((List.finRange n).foldl (fun total index =>
          total + toReal (get2 left row index) * toReal (get2 right index column)) 0 *
        toReal (get2 factor row column))
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| toReal_replayWeightedProducts left
    right factor ordinary row column hformat hleft hright hfactor found hresult

/-- The absolute form of `toReal_replayWeightedValues`. -/
@[roundoff_rule]
theorem abs_replayWeightedValues_sub_le [Storage Value] {rows keys width : Nat}
    (weights multiplier : Tensor Value [rows, keys]) (gradient : Tensor Value [rows, width])
    (ordinary : Value) (key : Fin keys) (column : Fin width) (hformat : format.isIEEE = true)
    (hweights : ∀ row, isFinite (get2 weights row key) = true)
    (hmultiplier : ∀ row, isFinite (get2 multiplier row key) = true)
    (hgradient : ∀ row, isFinite (get2 gradient row column) = true)
    (found : (Attention.replayWeightedValues? weights multiplier gradient ordinary key
      column).isSome)
    (hresult : isFinite ((Attention.replayWeightedValues? weights multiplier gradient ordinary
      key column).get found) = true) :
    |toReal ((Attention.replayWeightedValues? weights multiplier gradient ordinary key
        column).get found) -
        ((List.finRange rows).foldl (fun total row =>
        total + toReal (get2 weights row key) * toReal (get2 multiplier row key) *
          toReal (get2 gradient row column)) 0)| ≤
      Model.halfUlpAt format ((List.finRange rows).foldl (fun total row =>
        total + toReal (get2 weights row key) * toReal (get2 multiplier row key) *
          toReal (get2 gradient row column)) 0) := by
  rw [toReal_replayWeightedValues weights multiplier gradient ordinary key column hformat
    hweights hmultiplier hgradient found hresult]
  exact Model.abs_roundAt_sub_le _ _

/-- The mixed form of `toReal_replayWeightedValues`: one rounding. -/
@[roundoff_rule]
theorem mixedError_replayWeightedValues [Storage Value] {rows keys width : Nat}
    (weights multiplier : Tensor Value [rows, keys]) (gradient : Tensor Value [rows, width])
    (ordinary : Value) (key : Fin keys) (column : Fin width) (hformat : format.isIEEE = true)
    (hweights : ∀ row, isFinite (get2 weights row key) = true)
    (hmultiplier : ∀ row, isFinite (get2 multiplier row key) = true)
    (hgradient : ∀ row, isFinite (get2 gradient row column) = true)
    (found : (Attention.replayWeightedValues? weights multiplier gradient ordinary key
      column).isSome)
    (hresult : isFinite ((Attention.replayWeightedValues? weights multiplier gradient ordinary
      key column).get found) = true) :
    MixedError
      (toReal ((Attention.replayWeightedValues? weights multiplier gradient ordinary key
        column).get found))
      ((List.finRange rows).foldl (fun total row =>
        total + toReal (get2 weights row key) * toReal (get2 multiplier row key) *
          toReal (get2 gradient row column)) 0)
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| toReal_replayWeightedValues weights
    multiplier gradient ordinary key column hformat hweights hmultiplier hgradient found hresult

section Native

open ExecFloat.Binary (ofFloat32)

/-- A native `Float32` value of finite import encodes as the rational it denotes. -/
theorem native_encode_of_isFinite_float32 {x : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true) :
    QuotientArithmetic.encode x = some (.scalar ((Model.toRat? (HostFloat.toModel x)).getD 0)) := by
  obtain ⟨dyadic, decoded⟩ := Model.exists_toDyadic?_of_isFinite (x := HostFloat.toModel x) hx
  change (Model.toRat? (HostFloat.toModel x)).map Coefficients.scalar = _
  simp [Model.toRat?, decoded]

/-- Native `Float32` arithmetic decodes a coefficient as the host's conversion of its rational. -/
theorem native_decode_float32 (coefficients : CoefficientTree 0) :
    QuotientArithmetic.decode (α := Float32) coefficients =
      some (HostFloat.ofRat (CoefficientTree.primal coefficients)) := by
  cases coefficients with
  | scalar value => rfl

/-- At native entries of finite import the coefficient of a scaled contraction is the rational
running sum of the products of the entries' values, scaled. -/
private theorem productCoefficients_eq_float32 {_ : Storage Float32} {m n p groups : Nat}
    (left : Fin groups → Tensor Float32 [m, n]) (right : Fin groups → Tensor Float32 [n, p])
    (scale : Float32) (row : Fin m) (column : Fin p)
    (hleft : ∀ group index, isFinite (ofFloat32 (get2 (left group) row index) : Binary32) = true)
    (hright : ∀ group index,
      isFinite (ofFloat32 (get2 (right group) index column) : Binary32) = true)
    (hscale : isFinite (ofFloat32 scale : Binary32) = true) :
    Attention.productCoefficients? left right scale row column =
      some (Coefficients.scalar ((List.finRange groups).foldl (fun total group =>
        (List.finRange n).foldl (fun total index =>
          total + (Model.toRat? (HostFloat.toModel (get2 (left group) row index))).getD 0 *
            (Model.toRat? (HostFloat.toModel (get2 (right group) index column))).getD 0) total)
          ((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0) *
        (Model.toRat? (HostFloat.toModel scale)).getD 0)) := by
  have outer := foldl_encode_groups (QuotientArithmetic.encode (α := Float32))
    (fun x => (Model.toRat? (HostFloat.toModel x)).getD 0) left right row column
    (fun group index => native_encode_of_isFinite_float32 (hleft group index))
    (fun group index => native_encode_of_isFinite_float32 (hright group index))
    (List.finRange groups)
  have zero := native_encode_of_isFinite_float32 (x := 0)
    (by rw [ofFloat32_zero]; exact ExecFloat.Binary.isFinite_zero)
  unfold Attention.productCoefficients?
  simp only [native_encode_of_isFinite_float32 hscale, zero, Option.bind_eq_bind,
    Option.bind_some]
  simp only [Option.bind_eq_bind] at outer
  erw [outer]
  rfl

/-- A finite native replayed coefficient `q` is `q` rounded once to binary32, also when a zero
coefficient keeps the ordinary zero. -/
theorem toReal_replaySelect_float32 (q : ℚ) (ordinary : Float32)
    (hfinite : isFinite (ofFloat32 (if (q == 0 && ordinary == 0) = true then
      QuotientArithmetic.copyPrimal ordinary (HostFloat.ofRat q : Float32)
      else HostFloat.ofRat q) : Binary32) = true) :
    toReal (ofFloat32 (if (q == 0 && ordinary == 0) = true then
      QuotientArithmetic.copyPrimal ordinary (HostFloat.ofRat q : Float32)
      else HostFloat.ofRat q) : Binary32) = Model.roundAt FloatFormat.binary32 q := by
  by_cases zero : (q == 0 && ordinary == 0) = true
  · simp only [zero, ↓reduceIte] at hfinite ⊢
    change isFinite (ofFloat32 ordinary : Binary32) = true at hfinite
    change toReal (ofFloat32 ordinary : Binary32) = _
    obtain ⟨equal, ordinaryZero⟩ := Bool.and_eq_true_iff.mp zero
    have hzero : isFinite (ofFloat32 (0 : Float32) : Binary32) = true := by
      rw [ofFloat32_zero]; exact ExecFloat.Binary.isFinite_zero
    rw [beq_eq_decide_toReal_eq_ofFloat32 hfinite hzero, decide_eq_true_iff, ofFloat32_zero,
      ExecFloat.Binary.toReal_zero] at ordinaryZero
    rw [ordinaryZero, beq_iff_eq.mp equal, Rat.cast_zero, Model.roundAt_zero]
  · simp only [zero, Bool.false_eq_true, ↓reduceIte] at hfinite ⊢
    rw [toReal_ofFloat32_hostOfRat]
    exact ExecFloat.Binary.toReal_ofRat_eq_roundAt q
      ((ofFloat32_hostOfRat q).1.symm.trans hfinite)

/-- At native entries of finite import, a replay of a nonempty scaled contraction of finite import
imports as its exact value rounded once to binary32: the scaled sum of the products of the
imports' values. It holds at any storage of the scalar. -/
theorem toReal_ofFloat32_replayProducts {_ : Storage Float32} {m n p groups : Nat}
    (left : Fin (groups + 1) → Tensor Float32 [m, n])
    (right : Fin (groups + 1) → Tensor Float32 [n, p]) (scale ordinary : Float32) (row : Fin m)
    (column : Fin p)
    (hleft : ∀ group index, isFinite (ofFloat32 (get2 (left group) row index) : Binary32) = true)
    (hright : ∀ group index,
      isFinite (ofFloat32 (get2 (right group) index column) : Binary32) = true)
    (hscale : isFinite (ofFloat32 scale : Binary32) = true)
    (hresult : isFinite (ofFloat32 ((Attention.replayProducts? left right scale ordinary row
      column).getD ordinary) : Binary32) = true) :
    toReal (ofFloat32 ((Attention.replayProducts? left right scale ordinary row column).getD
        ordinary) : Binary32) =
      Model.roundAt FloatFormat.binary32 ((List.finRange groups).foldl
          (fun total group => total + (List.finRange n).foldl (fun total index =>
            total + toReal (ofFloat32 (get2 (left group.succ) row index) : Binary32) *
              toReal (ofFloat32 (get2 (right group.succ) index column) : Binary32)) 0)
          ((List.finRange n).foldl (fun total index =>
            total + toReal (ofFloat32 (get2 (left 0) row index) : Binary32) *
              toReal (ofFloat32 (get2 (right 0) index column) : Binary32)) 0) *
        toReal (ofFloat32 scale : Binary32)) := by
  rw [← cast_productSum (fun x => (Model.toRat? (HostFloat.toModel x)).getD 0)
    (fun x => toReal (ofFloat32 x : Binary32)) cast_toRat_hostToModel_float32 left right scale row
    column ((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0)
    (by rw [cast_toRat_hostToModel_float32, ofFloat32_zero, ExecFloat.Binary.toReal_zero])]
  unfold Attention.replayProducts? at hresult ⊢
  rw [productCoefficients_eq_float32 left right scale row column hleft hright hscale]
    at hresult ⊢
  dsimp only at hresult ⊢
  simp only [Option.bind_eq_bind, Option.bind_some] at hresult ⊢
  erw [native_decode_float32] at hresult ⊢
  simp only [Option.bind_some, Option.pure_def, Option.getD_some,
    CoefficientTree.primal] at hresult ⊢
  exact toReal_replaySelect_float32 _ ordinary hresult

/-- The absolute form of `toReal_ofFloat32_replayProducts`. -/
@[roundoff_rule]
theorem abs_ofFloat32_replayProducts_sub_le {_ : Storage Float32} {m n p groups : Nat}
    (left : Fin (groups + 1) → Tensor Float32 [m, n])
    (right : Fin (groups + 1) → Tensor Float32 [n, p]) (scale ordinary : Float32) (row : Fin m)
    (column : Fin p)
    (hleft : ∀ group index, isFinite (ofFloat32 (get2 (left group) row index) : Binary32) = true)
    (hright : ∀ group index,
      isFinite (ofFloat32 (get2 (right group) index column) : Binary32) = true)
    (hscale : isFinite (ofFloat32 scale : Binary32) = true)
    (hresult : isFinite (ofFloat32 ((Attention.replayProducts? left right scale ordinary row
      column).getD ordinary) : Binary32) = true) :
    |toReal (ofFloat32 ((Attention.replayProducts? left right scale ordinary row column).getD
        ordinary) : Binary32) -
        ((List.finRange groups).foldl
          (fun total group => total + (List.finRange n).foldl (fun total index =>
            total + toReal (ofFloat32 (get2 (left group.succ) row index) : Binary32) *
              toReal (ofFloat32 (get2 (right group.succ) index column) : Binary32)) 0)
          ((List.finRange n).foldl (fun total index =>
            total + toReal (ofFloat32 (get2 (left 0) row index) : Binary32) *
              toReal (ofFloat32 (get2 (right 0) index column) : Binary32)) 0) *
        toReal (ofFloat32 scale : Binary32))| ≤
      Model.halfUlpAt FloatFormat.binary32 ((List.finRange groups).foldl
          (fun total group => total + (List.finRange n).foldl (fun total index =>
            total + toReal (ofFloat32 (get2 (left group.succ) row index) : Binary32) *
              toReal (ofFloat32 (get2 (right group.succ) index column) : Binary32)) 0)
          ((List.finRange n).foldl (fun total index =>
            total + toReal (ofFloat32 (get2 (left 0) row index) : Binary32) *
              toReal (ofFloat32 (get2 (right 0) index column) : Binary32)) 0) *
        toReal (ofFloat32 scale : Binary32)) := by
  rw [toReal_ofFloat32_replayProducts left right scale ordinary row column hleft hright hscale
    hresult]
  exact Model.abs_roundAt_sub_le _ _

/-- The computed value of a native checked fold in an order is the order's sum of the computed
values. -/
@[roundoff_rule]
theorem checkedAdd_fold_fst_float32 (order : Tensor.ReduceOrder) (n : Nat)
    (start : Float32 × Nat) (value : Fin n → Float32 × Nat) :
    (order.fold n Attention.checkedAdd start value).1 =
      order.fold n (· + ·) start.1 fun i => (value i).1 :=
  checkedAdd_fold_fst_of (· + ·) (fun _ _ => rfl) order n start value

/-- At native entries of finite import the coefficient of a weighted contraction is the rational
running sum of the products of the entries' values, times the unit scale and the factor. -/
private theorem weightedProductCoefficients_eq_float32 {_ : Storage Float32} {m n p : Nat}
    (left : Tensor Float32 [m, n]) (right : Tensor Float32 [n, p])
    (factor : Tensor Float32 [m, p]) (row : Fin m) (column : Fin p)
    (hleft : ∀ index, isFinite (ofFloat32 (get2 left row index) : Binary32) = true)
    (hright : ∀ index, isFinite (ofFloat32 (get2 right index column) : Binary32) = true)
    (hfactor : isFinite (ofFloat32 (get2 factor row column) : Binary32) = true) :
    Attention.weightedProductCoefficients? left right factor row column =
      some (Coefficients.scalar ((List.finRange n).foldl (fun total index =>
          total + (Model.toRat? (HostFloat.toModel (get2 left row index))).getD 0 *
            (Model.toRat? (HostFloat.toModel (get2 right index column))).getD 0)
          ((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0) *
        (Model.toRat? (HostFloat.toModel (1 : Float32))).getD 0 *
        (Model.toRat? (HostFloat.toModel (get2 factor row column))).getD 0)) := by
  have zero := native_encode_of_isFinite_float32 (x := 0)
    (by rw [ofFloat32_zero]; exact ExecFloat.Binary.isFinite_zero)
  have one := native_encode_of_isFinite_float32 (x := 1)
    (by rw [ofFloat32_one]; exact ExecFloat.Binary.isFinite_one (by decide))
  have inner := foldl_encode_products (QuotientArithmetic.encode (α := Float32))
    (fun x => (Model.toRat? (HostFloat.toModel x)).getD 0) (List.finRange n)
    (fun index => get2 left row index) (fun index => get2 right index column)
    (fun index => native_encode_of_isFinite_float32 (hleft index))
    (fun index => native_encode_of_isFinite_float32 (hright index))
    ((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0)
  unfold Attention.weightedProductCoefficients? Attention.productCoefficients?
  simp only [one, zero, native_encode_of_isFinite_float32 hfactor, Option.bind_eq_bind,
    Option.bind_some, List.finRange_succ, List.finRange_zero, List.map_nil, List.foldl_cons,
    List.foldl_nil] at inner ⊢
  erw [inner]
  rfl

/-- At native entries of finite import the coefficient of a transposed value-gradient contraction
is the rational running sum of the products of the entries' values. -/
private theorem weightedValueCoefficients_eq_float32 {_ : Storage Float32} {rows keys width : Nat}
    (weights multiplier : Tensor Float32 [rows, keys]) (gradient : Tensor Float32 [rows, width])
    (key : Fin keys) (column : Fin width)
    (hweights : ∀ row, isFinite (ofFloat32 (get2 weights row key) : Binary32) = true)
    (hmultiplier : ∀ row, isFinite (ofFloat32 (get2 multiplier row key) : Binary32) = true)
    (hgradient : ∀ row, isFinite (ofFloat32 (get2 gradient row column) : Binary32) = true) :
    Attention.weightedValueCoefficients? weights multiplier gradient key column =
      some (Coefficients.scalar ((List.finRange rows).foldl (fun total row =>
        total + (Model.toRat? (HostFloat.toModel (get2 weights row key))).getD 0 *
          (Model.toRat? (HostFloat.toModel (get2 multiplier row key))).getD 0 *
          (Model.toRat? (HostFloat.toModel (get2 gradient row column))).getD 0)
        ((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0))) := by
  have zero := native_encode_of_isFinite_float32 (x := 0)
    (by rw [ofFloat32_zero]; exact ExecFloat.Binary.isFinite_zero)
  have folded := foldl_encode_triples (QuotientArithmetic.encode (α := Float32))
    (fun x => (Model.toRat? (HostFloat.toModel x)).getD 0) (List.finRange rows)
    (fun row => get2 weights row key) (fun row => get2 multiplier row key)
    (fun row => get2 gradient row column)
    (fun row => native_encode_of_isFinite_float32 (hweights row))
    (fun row => native_encode_of_isFinite_float32 (hmultiplier row))
    (fun row => native_encode_of_isFinite_float32 (hgradient row))
    ((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0)
  unfold Attention.weightedValueCoefficients?
  simp only [zero, Option.bind_eq_bind, Option.bind_some] at folded ⊢
  erw [folded]

/-- At native entries of finite import, a replay of a weighted contraction of finite import imports
as its exact value rounded once to binary32: the sum of the products of the imports' values, times
the factor's. It holds at any storage of the scalar. -/
theorem toReal_ofFloat32_replayWeightedProducts {_ : Storage Float32} {m n p : Nat}
    (left : Tensor Float32 [m, n]) (right : Tensor Float32 [n, p])
    (factor : Tensor Float32 [m, p]) (ordinary : Float32) (row : Fin m) (column : Fin p)
    (hleft : ∀ index, isFinite (ofFloat32 (get2 left row index) : Binary32) = true)
    (hright : ∀ index, isFinite (ofFloat32 (get2 right index column) : Binary32) = true)
    (hfactor : isFinite (ofFloat32 (get2 factor row column) : Binary32) = true)
    (hresult : isFinite (ofFloat32 ((Attention.replayWeightedProducts? left right factor ordinary
      row column).getD ordinary) : Binary32) = true) :
    toReal (ofFloat32 ((Attention.replayWeightedProducts? left right factor ordinary row
        column).getD ordinary) : Binary32) =
      Model.roundAt FloatFormat.binary32 ((List.finRange n).foldl (fun total index =>
          total + toReal (ofFloat32 (get2 left row index) : Binary32) *
            toReal (ofFloat32 (get2 right index column) : Binary32)) 0 *
        toReal (ofFloat32 (get2 factor row column) : Binary32)) := by
  rw [← cast_weightedProductSum (fun x => (Model.toRat? (HostFloat.toModel x)).getD 0)
    (fun x => toReal (ofFloat32 x : Binary32)) cast_toRat_hostToModel_float32 left right factor
    row column ((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0)
    ((Model.toRat? (HostFloat.toModel (1 : Float32))).getD 0)
    (by rw [cast_toRat_hostToModel_float32, ofFloat32_zero, ExecFloat.Binary.toReal_zero])
    (by rw [cast_toRat_hostToModel_float32, ofFloat32_one,
      ExecFloat.Binary.toReal_one (hformat := by decide)])]
  unfold Attention.replayWeightedProducts? at hresult ⊢
  rw [weightedProductCoefficients_eq_float32 left right factor row column hleft hright hfactor]
    at hresult ⊢
  dsimp only at hresult ⊢
  simp only [Option.bind_eq_bind, Option.bind_some] at hresult ⊢
  erw [native_decode_float32] at hresult ⊢
  simp only [Option.bind_some, Option.pure_def, Option.getD_some,
    CoefficientTree.primal] at hresult ⊢
  exact toReal_replaySelect_float32 _ ordinary hresult

/-- At native entries of finite import, a replay of a transposed value-gradient contraction of
finite import imports as its exact value rounded once to binary32: the sum of the products of both
factors' and the gradient's imports. It holds at any storage of the scalar. -/
theorem toReal_ofFloat32_replayWeightedValues {_ : Storage Float32} {rows keys width : Nat}
    (weights multiplier : Tensor Float32 [rows, keys]) (gradient : Tensor Float32 [rows, width])
    (ordinary : Float32) (key : Fin keys) (column : Fin width)
    (hweights : ∀ row, isFinite (ofFloat32 (get2 weights row key) : Binary32) = true)
    (hmultiplier : ∀ row, isFinite (ofFloat32 (get2 multiplier row key) : Binary32) = true)
    (hgradient : ∀ row, isFinite (ofFloat32 (get2 gradient row column) : Binary32) = true)
    (hresult : isFinite (ofFloat32 ((Attention.replayWeightedValues? weights multiplier gradient
      ordinary key column).getD ordinary) : Binary32) = true) :
    toReal (ofFloat32 ((Attention.replayWeightedValues? weights multiplier gradient ordinary key
        column).getD ordinary) : Binary32) =
      Model.roundAt FloatFormat.binary32 ((List.finRange rows).foldl (fun total row =>
        total + toReal (ofFloat32 (get2 weights row key) : Binary32) *
          toReal (ofFloat32 (get2 multiplier row key) : Binary32) *
          toReal (ofFloat32 (get2 gradient row column) : Binary32)) 0) := by
  rw [← cast_weightedValueSum (fun x => (Model.toRat? (HostFloat.toModel x)).getD 0)
    (fun x => toReal (ofFloat32 x : Binary32)) cast_toRat_hostToModel_float32 weights multiplier
    gradient key column ((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0)
    (by rw [cast_toRat_hostToModel_float32, ofFloat32_zero, ExecFloat.Binary.toReal_zero])]
  unfold Attention.replayWeightedValues? at hresult ⊢
  rw [weightedValueCoefficients_eq_float32 weights multiplier gradient key column hweights
    hmultiplier hgradient] at hresult ⊢
  dsimp only at hresult ⊢
  simp only [Option.bind_eq_bind, Option.bind_some] at hresult ⊢
  erw [native_decode_float32] at hresult ⊢
  simp only [Option.bind_some, Option.pure_def, Option.getD_some,
    CoefficientTree.primal] at hresult ⊢
  exact toReal_replaySelect_float32 _ ordinary hresult

/-- The absolute form of `toReal_ofFloat32_replayWeightedProducts`. -/
@[roundoff_rule]
theorem abs_ofFloat32_replayWeightedProducts_sub_le {_ : Storage Float32} {m n p : Nat}
    (left : Tensor Float32 [m, n]) (right : Tensor Float32 [n, p])
    (factor : Tensor Float32 [m, p]) (ordinary : Float32) (row : Fin m) (column : Fin p)
    (hleft : ∀ index, isFinite (ofFloat32 (get2 left row index) : Binary32) = true)
    (hright : ∀ index, isFinite (ofFloat32 (get2 right index column) : Binary32) = true)
    (hfactor : isFinite (ofFloat32 (get2 factor row column) : Binary32) = true)
    (hresult : isFinite (ofFloat32 ((Attention.replayWeightedProducts? left right factor ordinary
      row column).getD ordinary) : Binary32) = true) :
    |toReal (ofFloat32 ((Attention.replayWeightedProducts? left right factor ordinary row
        column).getD ordinary) : Binary32) -
        ((List.finRange n).foldl (fun total index =>
          total + toReal (ofFloat32 (get2 left row index) : Binary32) *
            toReal (ofFloat32 (get2 right index column) : Binary32)) 0 *
        toReal (ofFloat32 (get2 factor row column) : Binary32))| ≤
      Model.halfUlpAt FloatFormat.binary32 ((List.finRange n).foldl (fun total index =>
          total + toReal (ofFloat32 (get2 left row index) : Binary32) *
            toReal (ofFloat32 (get2 right index column) : Binary32)) 0 *
        toReal (ofFloat32 (get2 factor row column) : Binary32)) := by
  rw [toReal_ofFloat32_replayWeightedProducts left right factor ordinary row column hleft hright
    hfactor hresult]
  exact Model.abs_roundAt_sub_le _ _

/-- The absolute form of `toReal_ofFloat32_replayWeightedValues`. -/
@[roundoff_rule]
theorem abs_ofFloat32_replayWeightedValues_sub_le {_ : Storage Float32} {rows keys width : Nat}
    (weights multiplier : Tensor Float32 [rows, keys]) (gradient : Tensor Float32 [rows, width])
    (ordinary : Float32) (key : Fin keys) (column : Fin width)
    (hweights : ∀ row, isFinite (ofFloat32 (get2 weights row key) : Binary32) = true)
    (hmultiplier : ∀ row, isFinite (ofFloat32 (get2 multiplier row key) : Binary32) = true)
    (hgradient : ∀ row, isFinite (ofFloat32 (get2 gradient row column) : Binary32) = true)
    (hresult : isFinite (ofFloat32 ((Attention.replayWeightedValues? weights multiplier gradient
      ordinary key column).getD ordinary) : Binary32) = true) :
    |toReal (ofFloat32 ((Attention.replayWeightedValues? weights multiplier gradient ordinary key
        column).getD ordinary) : Binary32) -
        (List.finRange rows).foldl (fun total row =>
          total + toReal (ofFloat32 (get2 weights row key) : Binary32) *
            toReal (ofFloat32 (get2 multiplier row key) : Binary32) *
            toReal (ofFloat32 (get2 gradient row column) : Binary32)) 0| ≤
      Model.halfUlpAt FloatFormat.binary32 ((List.finRange rows).foldl (fun total row =>
        total + toReal (ofFloat32 (get2 weights row key) : Binary32) *
          toReal (ofFloat32 (get2 multiplier row key) : Binary32) *
          toReal (ofFloat32 (get2 gradient row column) : Binary32)) 0) := by
  rw [toReal_ofFloat32_replayWeightedValues weights multiplier gradient ordinary key column
    hweights hmultiplier hgradient hresult]
  exact Model.abs_roundAt_sub_le _ _

end Native

end TorchLean.Roundoff
