/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax
public import TorchLean.NN.Backend.Profile -- shake: keep
public import TorchLean.Tensor.ConfiguredBinary -- shake: keep
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Interval.Outward
public import FloatLib.Numerics.Enclosure.Interval.Real
public import TorchLean.Tensor.Op.Cert

/-!
# Numerical certificate enclosures

Source-range checks, real and IEEE enclosure predicates, replay checks and pointwise error
bounds for graph numerical certificates. A real value lies in an interval when it lies between the
real values of the endpoints (`Binary.Interval.RealMem`).

Everything is stated over the values of any binary format of FloatLib,
`ExecFloat (Configured.Family format code plan)`, at every width, encoding and storage. The
certificate structures are indexed by that carrier, whose format, storage plan and code instance
search reads off it (`ConfiguredCarrier`), so `SourceRange (Binary 8 23)` is a binary32 source
range and `SourceRange (Binary 5 10)` a binary16 one.

The tensor enclosure lemmas of the ReLU, absolute-value, square-root, reciprocal, addition,
subtraction, multiplication and softmax transfers, and of the scaled matrix contraction of two
matrices in the left fold, are stated on the operator's rule (`TorchLean.Op.rule?`) and registered
with `op_cert ... enclosure`.

The real, IEEE and decoded enclosures and the error relation are `Tensor.Forall` and
`Tensor.Forall₂` of a scalar predicate, the tensor lemmas lift the scalar transfers with
`Tensor.forall_map` and `Tensor.forall_zipWith`, and the replay check is `Tensor.all` of the
scalar check `withinRange`, read by `Tensor.all_eq_true_iff`.

Main declarations: `TensorEnclosed`, `isTensorWithinRange_eq_true_iff`,
`TensorErrorLe.of_check`, `sumLeftRange`.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat (Binary)
open FloatLib.Numerics (Interval)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean
namespace NumericalCertificate

open Tensor
open FloatLib.Floats.Formats.BinaryInterchange
open scoped BigOperators

/-- `α` is the carrier `ExecFloat (Configured.Family format code plan)` of a binary format, with
its format, storage plan and code type, which instance search reads off `α`. The certificate
structures take the carrier, as in `SourceRange (Binary 8 23)`, and state their fields over the
format's values. -/
class ConfiguredCarrier (α : Type) (format : outParam FloatFormat)
    (plan : outParam (Configured.StoragePlan format)) (code : outParam Type) : Prop

/-- The values of a binary format are its configured carrier. -/
instance {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type} :
    ConfiguredCarrier (ExecFloat (Configured.Family format code plan)) format plan code := ⟨⟩

variable {α : Type} {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ConfiguredCarrier α format plan code] [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-! ## Raw and checked source assumptions -/

/-- A range of the values of the format of `α` supplied for a source node: an input, a constant,
or a random draw (`rand` or `bernoulli`). -/
structure SourceRange (α : Type) [ConfiguredCarrier α format plan code] where
  /-- The id of the source node. -/
  nodeId : Nat
  /-- The interval supplied for the node. -/
  enclosure : Interval Value

/-- A source range prints as the structure of its node id and interval. -/
instance : Repr (SourceRange α) where
  reprPrec r _ := Std.Format.bracket "{ "
    (f!"nodeId := {repr r.nodeId}," ++ .line ++ f!"enclosure := {repr r.enclosure}") " }"

/-- A source range after the checker has established finite, ordered endpoints. -/
structure CheckedSourceRange (α : Type) [ConfiguredCarrier α format plan code]
    extends SourceRange α where
  /-- The endpoints of `enclosure` are finite and ordered. -/
  valid : Binary.Interval.Valid enclosure

/-- A checked source range prints as its `SourceRange`, without the proof `valid`. -/
instance : Repr (CheckedSourceRange α) where
  reprPrec r _ := repr r.toSourceRange

/-- Bitwise equality of the endpoints of two intervals.

Comparing the interchange words tells `+0` from `-0` and keeps the endpoints exactly as the
certificate wrote them. `Binary.Interval.Valid` rejects NaN endpoints separately.
-/
def isBitwiseEqualInterval (a b : Interval Value) : Bool :=
  Binary.toNatBits a.lo == Binary.toNatBits b.lo && Binary.toNatBits a.hi == Binary.toNatBits b.hi

/-- `Binary.Interval.leB` decides the proposition-level IEEE non-strict order. -/
theorem leB_eq_true_iff {x y : Value} :
    Binary.Interval.leB x y = true <-> LE.le x y :=
  (Model.Interval.le_iff_leB_eq_true
    (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)).symm.trans
    FloatLib.Floats.ExecFloat.Binary.le_iff_le_toModel.symm

/-! ## Real semantics of the arithmetic transfers

The checker propagates endpoints in the format and the graph specification is read over real
scalars. `Binary.Interval.RealMem` relates the two. The sum, difference, product, reciprocal and
square root theorems hold in every IEEE-encoded format (`format.isIEEE = true`), which
`ieee_format` proves for a concrete one such as binary32. Runtime rounding error is a separate
claim, which `RuntimeApprox.eval_approx` and `RuntimeApprox.backprop_approx` prove for a graph that
the caller builds. No theorem relates such a graph to a `TorchLean.IR.Graph`.
-/

/-- If the rational decodings of `interval`'s endpoints bound `value`, then `interval` encloses
`value`: finite endpoints have the same real value under both decodings. -/
theorem realMem_of_containsReal {interval : Interval Value} {value : ℝ}
    (h : interval.ContainsReal Binary.toRat? value) : Binary.Interval.RealMem interval value := by
  rcases h with ⟨lo, hi, hlo, hhi, hxlo, hxhi⟩
  cases ha : Binary.toRat? interval.lo with
  | none => simp [ha] at hlo
  | some a =>
    cases hb : Binary.toRat? interval.hi with
    | none => simp [hb] at hhi
    | some b =>
      simp [ha] at hlo
      simp [hb] at hhi
      subst lo hi
      change Binary.toReal interval.lo ≤ value ∧ value ≤ Binary.toReal interval.hi
      rw [Binary.toReal_of_toRat?_eq_some ha, Binary.toReal_of_toRat?_eq_some hb]
      exact ⟨hxlo, hxhi⟩

/-- If valid intervals `a` and `b` enclose `x` and `y` and their outward-rounded sum is valid, that
sum encloses `x + y`. -/
theorem add_realMem {a b : Interval Value} {x y : Real}
    (ha : Binary.Interval.Valid a) (hb : Binary.Interval.Valid b)
    (hout : Binary.Interval.Valid (Binary.Interval.add a b))
    (hx : Binary.Interval.RealMem a x) (hy : Binary.Interval.RealMem b y)
    (hformat : format.isIEEE = true := by ieee_format) :
    Binary.Interval.RealMem (Binary.Interval.add a b) (x + y) :=
  (Binary.Interval.eRealMem_coe_iff_of_valid hout _).mp
    (Binary.Interval.add_sound a b ha hb hx hy hformat)

/-- If valid intervals `a` and `b` enclose `x` and `y` and their outward-rounded difference is
valid, it encloses `x - y`. -/
theorem sub_realMem {a b : Interval Value} {x y : Real}
    (ha : Binary.Interval.Valid a) (hb : Binary.Interval.Valid b)
    (hout : Binary.Interval.Valid (Binary.Interval.sub a b))
    (hx : Binary.Interval.RealMem a x) (hy : Binary.Interval.RealMem b y)
    (hformat : format.isIEEE = true := by ieee_format) :
    Binary.Interval.RealMem (Binary.Interval.sub a b) (x - y) :=
  (Binary.Interval.eRealMem_coe_iff_of_valid hout _).mp
    (Binary.Interval.sub_sound a b ha hb hx hy hformat)

/-- If valid intervals `a` and `b` enclose `x` and `y` and their outward-rounded product is valid,
it encloses `x * y`. -/
theorem mul_realMem {a b : Interval Value} {x y : Real}
    (ha : Binary.Interval.Valid a) (hb : Binary.Interval.Valid b)
    (hout : Binary.Interval.Valid (Binary.Interval.mul a b))
    (hx : Binary.Interval.RealMem a x) (hy : Binary.Interval.RealMem b y)
    (hformat : format.isIEEE = true := by ieee_format) :
    Binary.Interval.RealMem (Binary.Interval.mul a b) (x * y) :=
  (Binary.Interval.eRealMem_coe_iff_of_valid hout _).mp
    (Binary.Interval.mul_sound a b ha hb hx hy hformat)

/-- The point `+0`. -/
def zeroRange : Interval Value :=
  Binary.Interval.point (ExecFloat.Binary.zero false)

/-- Outward-rounded enclosure of a left fold that adds `count` values from `range`, starting from
`+0` as the tensor reduction does. -/
def sumLeftRange (count : Nat) (range : Interval Value) : Interval Value :=
  (List.range count).foldl (fun acc _ => Binary.Interval.add acc range) zeroRange

/-- Enclose a scaled contraction without requiring its unscaled product to fit the format.

The rational calculation is exact, and only its final endpoints are rounded outward to the
format. When the ordinary staged enclosure in the format is finite, its endpoints widen the result
too. Replay checks the executed IEEE values against the returned interval, and the transfer assumes
nothing about how a native kernel evaluates the contraction.
-/
def scaledContractionRange? (count : Nat) (left right scale : Interval Value) :
    Option (Interval Value) := do
  let a ← left.decode? Binary.toRat?
  let b ← right.decode? Binary.toRat?
  let c ← scale.decode? Binary.toRat?
  let product ← Interval.mul? Interval.Internal.rationalOutwardRounding a b
  let sum : Interval Rat := ⟨count * product.lo, count * product.hi⟩
  let weighted ← Interval.mul? Interval.Internal.rationalOutwardRounding sum c
  let staged := Binary.Interval.mul
    (sumLeftRange count (Binary.Interval.mul left right)) scale
  let bounds := match staged.decode? Binary.toRat? with
    | none => weighted
    | some previous => ⟨min weighted.lo previous.lo, max weighted.hi previous.hi⟩
  Interval.encloseInterval? Binary.intervalRounding bounds

/-- If `scaledContractionRange?` succeeds with `output`, then `output` contains
`(∑ i, x i * y i) * coefficient` for all summands and coefficients drawn from the input intervals.

Without `h`, the successful outward rounding, there is no finite enclosure and so no certificate.
The statement concerns the real expression, and concrete IEEE values pass replay separately.
-/
theorem scaledContractionRange?_sound {count : Nat}
    {left right scale output : Interval Value}
    (h : scaledContractionRange? count left right scale = some output)
    (x y : Fin count → ℝ) (coefficient : ℝ)
    (hx : ∀ i, left.ContainsReal Binary.toRat? (x i))
    (hy : ∀ i, right.ContainsReal Binary.toRat? (y i))
    (hc : scale.ContainsReal Binary.toRat? coefficient) :
    output.ContainsReal Binary.toRat? ((∑ i, x i * y i) * coefficient) := by
  simp only [scaledContractionRange?, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨a, ha, b, hb, c, hc', product, hp, weighted, hw, hout⟩ := h
  have hproduct (i : Fin count) :
      (product.lo : ℝ) ≤ x i * y i ∧ x i * y i ≤ (product.hi : ℝ) := by
    apply (Interval.containsReal_some_iff product _).1
    exact Interval.containsReal_mul? Interval.Internal.rationalOutwardRounding hp
      ((Interval.containsReal_some_iff _ _).2
        ((Interval.containsReal_iff_of_decode? ha _).1 (hx i)))
      ((Interval.containsReal_some_iff _ _).2
        ((Interval.containsReal_iff_of_decode? hb _).1 (hy i)))
  have hsum : (⟨count * product.lo, count * product.hi⟩ : Interval Rat).ContainsReal some
      (∑ i, x i * y i) := by
    rw [Interval.containsReal_some_iff]
    constructor
    · simpa using Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => (hproduct i).1)
    · simpa using Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => (hproduct i).2)
  have hweighted : weighted.ContainsReal some ((∑ i, x i * y i) * coefficient) :=
    Interval.containsReal_mul? Interval.Internal.rationalOutwardRounding hw hsum
      ((Interval.containsReal_some_iff _ _).2
        ((Interval.containsReal_iff_of_decode? hc' _).1 hc))
  apply Interval.containsReal_encloseInterval? Binary.intervalRounding hout
  cases hstaged : (Binary.Interval.mul
      (sumLeftRange count (Binary.Interval.mul left right)) scale).decode? Binary.toRat? with
  | none => simpa [hstaged] using (Interval.containsReal_some_iff _ _).1 hweighted
  | some previous =>
      have hw := (Interval.containsReal_some_iff _ _).1 hweighted
      simp only [Rat.cast_min, Rat.cast_max]
      exact ⟨(min_le_left _ _).trans hw.1, hw.2.trans (le_max_left _ _)⟩

/-- Each entry of the real grouped matrix specification `Attention.scaledProductsSlice` with
one group lies in the output of `scaledContractionRange?`. The proof never equates rounded staged
multiplication with coefficient replay. -/
theorem scaledProductsSlice_contains {m n p : Nat}
    {left right scale output : Interval Value}
    (h : scaledContractionRange? n left right scale = some output)
    (a : Tensor ℝ [m, n]) (b : Tensor ℝ [n, p]) (coefficient : ℝ)
    (ha : ∀ i k, left.ContainsReal Binary.toRat? (get2 a i k))
    (hb : ∀ k j, right.ContainsReal Binary.toRat? (get2 b k j))
    (hc : scale.ContainsReal Binary.toRat? coefficient) (i : Fin m) (j : Fin p) :
    output.ContainsReal Binary.toRat?
      (get2 (Attention.scaledProductsSlice (fun _ : Fin 1 => a) (fun _ => b) coefficient)
        i j) := by
  simp only [Attention.scaledProductsSlice_one Numeric.QuotientArithmetic.supported_real,
    Bool.false_eq_true, ↓reduceIte]
  have hentry : get2 (Tensor.scale (Tensor.matmul a b) coefficient) i j =
      (∑ k, get2 a i k * get2 b k j) * coefficient := by
    simp [Tensor.scale, Tensor.get2_matmul_eq_sum]
  rw [hentry]
  exact scaledContractionRange?_sound h (fun k => get2 a i k) (fun k => get2 b k j)
    coefficient (ha i) (fun k => hb k j) hc

/-- If a valid interval `a` encloses `x` and its outward-rounded reciprocal is valid, that
reciprocal encloses `x⁻¹`. -/
theorem inv_realMem {a : Interval Value} {x : Real}
    (ha : Binary.Interval.Valid a) (hout : Binary.Interval.Valid (Binary.Interval.inv a))
    (hx : Binary.Interval.RealMem a x) (hformat : format.isIEEE = true := by ieee_format) :
    Binary.Interval.RealMem (Binary.Interval.inv a) x⁻¹ := by
  have h := (Binary.Interval.eRealMem_coe_iff_of_valid hout _).mp
    (Binary.Interval.inv_sound a ha hx hformat)
  rw [one_div] at h
  exact h

/-- Every scalar entry of a shape-indexed real tensor lies in one interval. -/
abbrev TensorEnclosed (interval : Interval Value) {shape : Shape}
    (tensor : Tensor Real shape) : Prop :=
  Tensor.Forall (Binary.Interval.RealMem interval) tensor

/-- The grouped real matrix result satisfies the tensor enclosure used by graph certificates. -/
theorem scaledProductsSlice_enclosed {m n p : Nat}
    {left right scale output : Interval Value}
    (h : scaledContractionRange? n left right scale = some output)
    (a : Tensor ℝ [m, n]) (b : Tensor ℝ [n, p]) (coefficient : ℝ)
    (ha : ∀ i k, left.ContainsReal Binary.toRat? (get2 a i k))
    (hb : ∀ k j, right.ContainsReal Binary.toRat? (get2 b k j))
    (hc : scale.ContainsReal Binary.toRat? coefficient) :
    TensorEnclosed output
      (Attention.scaledProductsSlice (fun _ : Fin 1 => a) (fun _ => b) coefficient) := by
  refine Tensor.forall_iff.mpr ?_
  rintro ⟨i, j, ⟨⟩⟩
  simpa only [Tensor.get2_eq_apply] using
    realMem_of_containsReal (scaledProductsSlice_contains h a b coefficient ha hb hc i j)

/-- The exact executable interval `[0,1]`, with the endpoints `+0` and `1` of the format, which
every format holds (`Model.isFinite_posOne`). -/
def unitInterval : Interval Value :=
  { lo := Binary.zero false, hi := Binary.ofModel (Model.posOne format) }

/-- The exact executable interval `[-1,1]`. -/
def signedUnitInterval : Interval Value :=
  { lo := Binary.ofModel (Model.negOne format), hi := Binary.ofModel (Model.posOne format) }

/-- Executable test for a nonnegative finite endpoint. Both signed zeros pass, as does any value
with a clear sign bit, and interval validity supplies finiteness. -/
def isNonnegativeEndpoint (x : Value) : Bool :=
  ExecFloat.Binary.isZero x || !ExecFloat.Binary.signBit x

private theorem toReal_posZero :
    (ExecFloat.Binary.toModel (ExecFloat.Binary.zero false : Value)).toReal = 0 := by
  have hmodel : ExecFloat.Binary.toModel (ExecFloat.Binary.zero false : Value) =
      Model.zero format false :=
    ExecFloat.Binary.toModel_ofModel _
  exact (congrArg Model.toReal hmodel).trans (Model.toReal_zero _ _)

/-- A zero of either sign is finite in every format. -/
private theorem isFinite_modelZero (sign : Bool) : Model.isFinite (Model.zero format sign) = true :=
  Model.isFinite_eq_true_of_isZero_eq_true _ (Model.isZero_zero format sign)

/-- A tensor is enclosed by an interval exactly when each of its entries is. -/
theorem tensorEnclosed_iff {interval : Interval Value} :
    ∀ {shape : Shape} {x : Tensor Real shape},
      TensorEnclosed interval x ↔ ∀ c, Binary.Interval.RealMem interval (x c)
  | .scalar, _ => ⟨fun h c => by cases c; exact h, fun h => h PUnit.unit⟩
  | .dim _ _, x =>
    ⟨fun h c => by simpa only [unstack_apply] using tensorEnclosed_iff.1 (h c.1) c.2,
      fun h i => tensorEnclosed_iff.2 fun c => by simpa only [unstack_apply] using h (i, c)⟩

/-- The real softmax along any axis (`Op.softmax`) is enclosed by the certificate transfer
`[0,1]`. -/
@[op_cert Op.softmax enclosure]
theorem softmax_tensorEnclosed {s : Shape} (dim : Fin s.rank) (input : Tensor Real s) :
    TensorEnclosed (unitInterval (format := format) (plan := plan) (code := code))
      (((Op.softmax (s := s) dim).rule? (α := ℝ) |>.get rfl).forward (input, ())).1 := by
  change TensorEnclosed _ (Tensor.softmax input dim)
  refine tensorEnclosed_iff.2 fun c => ?_
  rw [Tensor.softmax_apply]
  have h : ∀ {m : Nat} (v : Tensor Real [m]) (i : Fin m),
      (Softmax.vec v).getScalar i ∈ Set.Icc (0 : ℝ) 1 := by
    intro m v i
    cases m with
    | zero => exact i.elim0
    | succ m => exact Softmax.vec_mem_unitInterval v i
  have hone : (ExecFloat.Binary.toModel (Binary.ofModel (Model.posOne format) : Value)).toReal =
      1 := by
    rw [ExecFloat.Binary.toModel_ofModel]
    exact Model.toReal_posOne format
  simpa [Binary.Interval.RealMem, Binary.Interval.toModel, unitInterval, toReal_posZero, hone]
    using h _ _

/-- If a valid interval `a` encloses `x`, the ReLU interval transfer encloses `max x 0`. -/
theorem relu_realMem {a : Interval Value} {x : Real}
    (ha : Binary.Interval.Valid a) (hx : Binary.Interval.RealMem a x) :
    Binary.Interval.RealMem (Binary.Interval.relu a) (max x 0) := by
  change Model.Interval.RealMem (Binary.Interval.toModel (Binary.Interval.relu a)) (max x 0)
  simp only [Binary.Interval.toModel_relu]
  change
    Model.toReal (Model.maximum (Binary.Interval.toModel a).lo (Model.zero _ false)) ≤ max x 0 ∧
    max x 0 ≤ Model.toReal (Model.maximum (Binary.Interval.toModel a).hi (Model.zero _ false))
  rw [Model.toReal_maximum_eq_max_of_isFinite _ _ ha.1 (isFinite_modelZero false),
    Model.toReal_maximum_eq_max_of_isFinite _ _ ha.2.1 (isFinite_modelZero false),
    Model.toReal_zero]
  exact ⟨max_le_max hx.1 le_rfl, max_le_max hx.2 le_rfl⟩

/-- If a valid interval `a` encloses `x`, the absolute-value interval transfer encloses `|x|`. -/
theorem abs_realMem {a : Interval Value} {x : Real}
    (ha : Binary.Interval.Valid a) (hx : Binary.Interval.RealMem a x) :
    Binary.Interval.RealMem (Binary.Interval.abs a) |x| := by
  change Model.Interval.RealMem (Binary.Interval.toModel (Binary.Interval.abs a)) |x|
  simp only [Binary.Interval.toModel_abs]
  change Model.Interval.RealMem (Binary.Interval.toModel a) x at hx
  by_cases hneg : Model.Interval.leB (Binary.Interval.toModel a).hi (Model.zero _ true) = true
  · have hhiNonpos : Model.toReal (Binary.Interval.toModel a).hi ≤ 0 := by
      simpa only [Model.toReal_zero] using
        (Model.Interval.leB_eq_true_iff_toReal_le_of_isFinite
          _ _ ha.2.1 (isFinite_modelZero true)).mp hneg
    have hxNonpos : x <= 0 := hx.2.trans hhiNonpos
    rw [Model.Interval.abs, ite_eq_left hneg, abs_of_nonpos hxNonpos]
    change Model.toReal (Model.neg (Binary.Interval.toModel a).hi) ≤ -x ∧
      -x ≤ Model.toReal (Model.neg (Binary.Interval.toModel a).lo)
    rw [Model.toReal_neg _ ha.2.1, Model.toReal_neg _ ha.1]
    exact ⟨neg_le_neg hx.2, neg_le_neg hx.1⟩
  · by_cases hpos : Model.Interval.leB (Model.zero _ false) (Binary.Interval.toModel a).lo = true
    · have hloNonneg : 0 ≤ Model.toReal (Binary.Interval.toModel a).lo := by
        simpa only [Model.toReal_zero] using
          (Model.Interval.leB_eq_true_iff_toReal_le_of_isFinite
            _ _ (isFinite_modelZero false) ha.1).mp hpos
      have hxNonneg : 0 <= x := hloNonneg.trans hx.1
      rw [Model.Interval.abs, ite_eq_right hneg, ite_eq_left hpos, abs_of_nonneg hxNonneg]
      exact hx
    · rw [Model.Interval.abs, ite_eq_right hneg, ite_eq_right hpos]
      change Model.toReal (Model.zero _ false) ≤ |x| ∧
        |x| ≤ Model.toReal (Model.maximum
          (Model.neg (Binary.Interval.toModel a).lo) (Binary.Interval.toModel a).hi)
      rw [Model.toReal_zero, Model.toReal_maximum_eq_max_of_isFinite _ _
        (by simpa only [Model.isFinite_neg] using ha.1) ha.2.1,
        Model.toReal_neg _ ha.1]
      refine ⟨abs_nonneg x, (abs_le).2 ⟨?_, hx.2.trans (le_max_right _ _)⟩⟩
      have := le_max_left
        (-Model.toReal (Binary.Interval.toModel a).lo) (Model.toReal (Binary.Interval.toModel a).hi)
      linarith [hx.1]

private theorem toReal_nonneg_of_endpoint {x : Value}
    (hdomain : isNonnegativeEndpoint x = true) :
    0 ≤ (ExecFloat.Binary.toModel x).toReal := by
  by_cases hzero : ExecFloat.Binary.isZero x = true
  · exact (Model.toReal_eq_zero_of_isZero (ExecFloat.Binary.toModel x) hzero).ge
  · have hsign : ExecFloat.Binary.signBit x = false := by
      simpa [isNonnegativeEndpoint, hzero] using hdomain
    exact Model.toReal_nonneg_of_signBit_eq_false hsign

/-- For a valid interval `a` enclosing `x`, directed interval square root encloses `Real.sqrt x`
when `a.lo` passes `isNonnegativeEndpoint` and the result is valid. The upper endpoint needs no sign
test, since interval order makes it at least the lower one. -/
theorem sqrt_realMem {a : Interval Value} {x : Real}
    (ha : Binary.Interval.Valid a) (hlo : isNonnegativeEndpoint a.lo = true)
    (hout : Binary.Interval.Valid (Binary.Interval.sqrt a))
    (hx : Binary.Interval.RealMem a x) (hformat : format.isIEEE = true := by ieee_format) :
    Binary.Interval.RealMem (Binary.Interval.sqrt a) (Real.sqrt x) :=
  (Binary.Interval.eRealMem_coe_iff_of_valid hout _).mp
    (Binary.Interval.sqrt_sound a ha (toReal_nonneg_of_endpoint hlo) hx hformat)

/-- Tensor-level soundness of the ReLU interval transfer for `Op.relu`. -/
@[op_cert Op.relu enclosure]
theorem relu_tensorEnclosed {shape : Shape} {x : Tensor Real shape}
    {a : Interval Value} (ha : Binary.Interval.Valid a) (hx : TensorEnclosed a x) :
    TensorEnclosed (Binary.Interval.relu a)
      (((Op.relu (s := shape)).rule? (α := ℝ) |>.get rfl).forward (x, ())).1 := by
  change TensorEnclosed _ (Tensor.map Activation.relu x)
  rw [show (Activation.relu : ℝ → ℝ) = fun value => max value 0 from
    funext Activation.relu_eq_max]
  exact Tensor.forall_map hx fun _ hx' => relu_realMem ha hx'

/-- Tensor-level soundness of the absolute-value interval transfer for `Op.abs`. -/
@[op_cert Op.abs enclosure]
theorem abs_tensorEnclosed {shape : Shape} {x : Tensor Real shape}
    {a : Interval Value} (ha : Binary.Interval.Valid a) (hx : TensorEnclosed a x) :
    TensorEnclosed (Binary.Interval.abs a)
      (((Op.abs (s := shape)).rule? (α := ℝ) |>.get rfl).forward (x, ())).1 := by
  change TensorEnclosed _ (Tensor.map (fun t => |t|) x)
  exact Tensor.forall_map hx fun _ hx' => abs_realMem ha hx'

/-- Tensor-level soundness of directed interval square root for `Op.sqrt .unclamped`. -/
@[op_cert Op.sqrt enclosure]
theorem sqrt_tensorEnclosed {shape : Shape} {x : Tensor Real shape}
    {a : Interval Value} (ha : Binary.Interval.Valid a)
    (hlo : isNonnegativeEndpoint a.lo = true)
    (hout : Binary.Interval.Valid (Binary.Interval.sqrt a)) (hx : TensorEnclosed a x)
    (hformat : format.isIEEE = true := by ieee_format) :
    TensorEnclosed (Binary.Interval.sqrt a)
      (((Op.sqrt (s := shape) .unclamped).rule? (α := ℝ) |>.get rfl).forward (x, ())).1 := by
  change TensorEnclosed _ (Tensor.map Real.sqrt x)
  exact Tensor.forall_map hx fun _ hx' => sqrt_realMem ha hlo hout hx' hformat

/-- Tensor-level soundness of outward-rounded interval addition for `Op.add`. -/
@[op_cert Op.add enclosure]
theorem add_tensorEnclosed {shape : Shape} {x y : Tensor Real shape}
    {a b : Interval Value}
    (ha : Binary.Interval.Valid a) (hb : Binary.Interval.Valid b)
    (hout : Binary.Interval.Valid (Binary.Interval.add a b))
    (hx : TensorEnclosed a x) (hy : TensorEnclosed b y)
    (hformat : format.isIEEE = true := by ieee_format) :
    TensorEnclosed (Binary.Interval.add a b)
      (((Op.add (s := shape)).rule? (α := ℝ) |>.get rfl).forward (x, y, ())).1 :=
  Tensor.forall_zipWith hx hy fun _ _ hx' hy' => add_realMem ha hb hout hx' hy' hformat

/-- Tensor-level soundness of outward-rounded interval subtraction for `Op.sub`. -/
@[op_cert Op.sub enclosure]
theorem sub_tensorEnclosed {shape : Shape} {x y : Tensor Real shape}
    {a b : Interval Value}
    (ha : Binary.Interval.Valid a) (hb : Binary.Interval.Valid b)
    (hout : Binary.Interval.Valid (Binary.Interval.sub a b))
    (hx : TensorEnclosed a x) (hy : TensorEnclosed b y)
    (hformat : format.isIEEE = true := by ieee_format) :
    TensorEnclosed (Binary.Interval.sub a b)
      (((Op.sub (s := shape)).rule? (α := ℝ) |>.get rfl).forward (x, y, ())).1 :=
  Tensor.forall_zipWith hx hy fun _ _ hx' hy' => sub_realMem ha hb hout hx' hy' hformat

/-- Tensor-level soundness of outward-rounded interval multiplication for `Op.mul`. -/
@[op_cert Op.mul enclosure]
theorem mul_tensorEnclosed {shape : Shape} {x y : Tensor Real shape}
    {a b : Interval Value}
    (ha : Binary.Interval.Valid a) (hb : Binary.Interval.Valid b)
    (hout : Binary.Interval.Valid (Binary.Interval.mul a b))
    (hx : TensorEnclosed a x) (hy : TensorEnclosed b y)
    (hformat : format.isIEEE = true := by ieee_format) :
    TensorEnclosed (Binary.Interval.mul a b)
      (((Op.mul (s := shape)).rule? (α := ℝ) |>.get rfl).forward (x, y, ())).1 :=
  Tensor.forall_zipWith hx hy fun _ _ hx' hy' => mul_realMem ha hb hout hx' hy' hformat

/-- Tensor-level soundness of the outward-rounded interval reciprocal for `Op.reciprocal`: if a
valid interval `a` encloses every entry of `x` and `Binary.Interval.inv a` is valid, that interval
encloses every entry of `1 / x`. The reciprocal transfer rejects an `a` that contains zero. -/
@[op_cert Op.reciprocal enclosure]
theorem reciprocal_tensorEnclosed {shape : Shape} {x : Tensor Real shape}
    {a : Interval Value} (ha : Binary.Interval.Valid a)
    (hout : Binary.Interval.Valid (Binary.Interval.inv a)) (hx : TensorEnclosed a x)
    (hformat : format.isIEEE = true := by ieee_format) :
    TensorEnclosed (Binary.Interval.inv a)
      (((Op.reciprocal (s := shape)).rule? (α := ℝ) |>.get rfl).forward (x, ())).1 := by
  change TensorEnclosed _ (Tensor.map (fun t => 1 / t) x)
  exact Tensor.forall_map hx fun _ hx' => by
    simpa only [one_div] using inv_realMem ha hout hx' hformat

/-- Tensor-level soundness of the scaled contraction transfer for `Op.scaledMatmul` on two
matrices in the left fold: when `scaledContractionRange?` returns `output` for intervals that
contain every entry of `a`, every entry of `b` and the scale `c`, `output` encloses every entry of
the operator's real forward, the one-group `Attention.scaledProductsSlice` of `a`, `b` and `c`. -/
@[op_cert Op.scaledMatmul enclosure]
theorem scaledMatmul_tensorEnclosed {m n p : Nat} {hl : false = true → m = 1}
    {hr : false = true → p = 1} {hA hB : Shape.CanBroadcastTo [] []}
    {left right scale output : Interval Value}
    (h : scaledContractionRange? n left right scale = some output)
    (a : Tensor ℝ [m, n]) (b : Tensor ℝ [n, p]) (c : Tensor ℝ [])
    (ha : ∀ i k, left.ContainsReal Binary.toRat? (get2 a i k))
    (hb : ∀ k j, right.ContainsReal Binary.toRat? (get2 b k j))
    (hc : scale.ContainsReal Binary.toRat? c.item) :
    TensorEnclosed output
      (((Op.scaledMatmul (m := m) (n := n) (p := p) false false hl hr hA hB).rule? (α := ℝ)
        |>.get rfl).forward (a, b, c, ())).1 := by
  change TensorEnclosed output (Attention.scaledMatmul hA hB a b c.item)
  rw [Attention.scaledMatmul_eq_products]
  simp only [Attention.scaledMatmul.products, Tensor.broadcast_self,
    Attention.scaledMatmul.slice_leftFold]
  exact scaledProductsSlice_enclosed h a b c.item ha hb hc

/-! ## Replay against bit-level graph execution -/

/-- A value is finite and lies between the endpoints of `interval` in the IEEE order. -/
def IEEEMem (interval : Interval Value) (x : Value) : Prop :=
  ExecFloat.Binary.isFinite x = true ∧ LE.le interval.lo x ∧ LE.le x interval.hi

/-- Executable check that a value is finite and lies in an interval. -/
def withinRange (interval : Interval Value) (x : Value) : Bool :=
  ExecFloat.Binary.isFinite x &&
    (Binary.Interval.leB interval.lo x && Binary.Interval.leB x interval.hi)

/-- `withinRange` returns `true` exactly when `IEEEMem` holds. -/
theorem withinRange_eq_true_iff {interval : Interval Value} {x : Value} :
    withinRange interval x = true <-> IEEEMem interval x := by
  simp [withinRange, IEEEMem, leB_eq_true_iff]

/-- Executable check that every tensor entry lies in an interval. -/
def isTensorWithinRange (interval : Interval Value) {shape : Shape}
    (tensor : Tensor Value shape) : Bool :=
  tensor.all (withinRange interval)

/-- Proposition expressed by `isTensorWithinRange`: every entry is in the interval (`IEEEMem`). -/
abbrev IEEETensorEnclosed (interval : Interval Value) {shape : Shape}
    (tensor : Tensor Value shape) : Prop :=
  Tensor.Forall (IEEEMem interval) tensor

/-- `isTensorWithinRange` returns `true` exactly when `IEEETensorEnclosed` holds. -/
theorem isTensorWithinRange_eq_true_iff {interval : Interval Value}
    {shape : Shape} {tensor : Tensor Value shape} :
    isTensorWithinRange interval tensor = true <-> IEEETensorEnclosed interval tensor := by
  simp only [isTensorWithinRange, Tensor.all_eq_true_iff, withinRange_eq_true_iff]

/-! ## From checked ranges to explicit error bounds -/

/-- Every entry of an executable tensor, decoded to a real number, lies in `interval`. The
approximation layer works with these real values, while `IEEETensorEnclosed` compares entries in
the IEEE order. -/
abbrev DecodedTensorEnclosed (interval : Interval Value) {shape : Shape}
    (tensor : Tensor Value shape) : Prop :=
  Tensor.Forall (fun x => Binary.Interval.RealMem interval (ExecFloat.Binary.toModel x).toReal)
    tensor

/-- For a valid interval, `IEEETensorEnclosed` implies `DecodedTensorEnclosed`. The IEEE predicate
requires every entry to be finite, so NaN and the infinities never receive a real value. -/
theorem decodedTensorEnclosed_of_ieeeTensorEnclosed {interval : Interval Value}
    (valid : Binary.Interval.Valid interval) :
    ∀ {shape : Shape} {tensor : Tensor Value shape},
      IEEETensorEnclosed interval tensor -> DecodedTensorEnclosed interval tensor := by
  intro shape tensor htensor
  refine Tensor.forall_iff.mpr fun coordinate => ?_
  have h := Tensor.forall_iff.mp htensor coordinate
  exact ⟨(ExecFloat.Binary.le_iff_toReal_le valid.1 h.1).mp h.2.1,
    (ExecFloat.Binary.le_iff_toReal_le h.1 valid.2.1).mp h.2.2⟩

/-- Every entry of an executable tensor is within `eps` of the matching entry of a real
specification tensor. Both tensors share one shape index, so the relation hides no runtime shape
cast. -/
abbrev TensorErrorLe (eps : Real) {shape : Shape} (exact : Tensor Real shape)
    (computed : Tensor Value shape) : Prop :=
  Tensor.Forall₂ (fun e c => |(ExecFloat.Binary.toModel c).toReal - e| <= eps) exact computed

/-- Width of a finite executable interval, interpreted in the reals. -/
noncomputable def intervalWidth (interval : Interval Value) : Real :=
  (ExecFloat.Binary.toModel interval.hi).toReal - (ExecFloat.Binary.toModel interval.lo).toReal

/-- A valid interval has nonnegative real width. -/
theorem intervalWidth_nonneg {interval : Interval Value}
    (valid : Binary.Interval.Valid interval) :
    0 <= intervalWidth interval := by
  change 0 ≤ Model.toReal (Binary.Interval.toModel interval).hi -
    Model.toReal (Binary.Interval.toModel interval).lo
  exact sub_nonneg.mpr (Model.Interval.Valid.toReal_ordered valid)

/-- Two tensors enclosed by the same interval differ entrywise by at most its width. -/
theorem TensorErrorLe.of_enclosed {interval : Interval Value} :
    ∀ {shape : Shape} {exact : Tensor Real shape} {computed : Tensor Value shape},
      TensorEnclosed interval exact ->
      DecodedTensorEnclosed interval computed ->
      TensorErrorLe (intervalWidth interval) exact computed := by
  intro shape exact computed hexact hcomputed
  refine Tensor.forall₂_iff.mpr fun coordinate => ?_
  have he := Tensor.forall_iff.mp hexact coordinate
  have hc := Tensor.forall_iff.mp hcomputed coordinate
  change |Model.toReal (ExecFloat.Binary.toModel (computed coordinate)) - exact coordinate| ≤
    Model.toReal (Binary.Interval.toModel interval).hi -
      Model.toReal (Binary.Interval.toModel interval).lo
  apply (abs_le).2
  constructor <;> linarith [he.1, he.2, hc.1, hc.2]

/-- If a valid `interval` encloses the real tensor `exact` and `isTensorWithinRange` accepts
`computed`, every entry of `computed` is within `intervalWidth interval` of `exact`. Graph-wide
numerical certificates apply it to each certificate row (`SomeTensorErrorLe.of_check`). -/
theorem TensorErrorLe.of_check {interval : Interval Value}
    (valid : Binary.Interval.Valid interval) {shape : Shape} {exact : Tensor Real shape}
    {computed : Tensor Value shape}
    (hexact : TensorEnclosed interval exact)
    (hcheck : isTensorWithinRange interval computed = true) :
    TensorErrorLe (intervalWidth interval) exact computed :=
  of_enclosed hexact <|
    decodedTensorEnclosed_of_ieeeTensorEnclosed valid <|
      isTensorWithinRange_eq_true_iff.mp hcheck

end NumericalCertificate
end TorchLean
