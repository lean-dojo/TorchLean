/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Graph
public import TorchLean.Verify.CROWN.Activation
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Rep.Traversal.Sequence
public import TorchLean.Verify.Tensor
public import TorchLean.Tensor.SomeTensor

/-!
# Interval transfers on flat boxes

The interval transfer functions of the bound passes, on flat boxes (`FlatBox`) and flat tensors
(`FlatTensor`): elementwise arithmetic and activations, the concatenation layout,
reductions, the softmax and layer-norm ranges, the linear layer on its parameters
(`TorchLean.SomeLinear`), the dimension casts they need, the hull and the intersection of two boxes
(`FlatBox.combine`), and the input subdivision of `Refinement` (`split?` at the widest coordinate,
`bound` under a work budget). None of them reads a graph, and the passes over registered operators
(`TorchLean.CROWN.Op`) call them.
-/

public section

open FloatLib.Numerics (Interval)
open TorchLean.Shape.Coord (linearize unlinearize)
open TorchLean.Shape (size)

namespace TorchLean.CROWN

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

open BoundOps
open Graph

/--
A rank-one tensor packed with its length, used by the flat LiRPA engine: the tensor package
`SomeTensorOf` at the family `n ↦ [n]`.

Graph nodes carry dimensions found while lowering, so a length cannot always appear in the
surrounding static type, and `FlatTensor` keeps it as the index of the package,
`SomeTensorOf.shape`.
-/
abbrev FlatTensor (α : Type) [Storage α] := SomeTensorOf (fun n : Nat => [n]) α

/-- Geometry shared by all concat transfers, preserving parent occurrences in list order. -/
structure CatLayout where
  /-- Dimensions before the selected axis. -/
  leading : Shape
  /-- Dimensions after the selected axis. -/
  trailing : Shape
  /-- Selected-axis length of each parent occurrence, including zero lengths. -/
  lengths : List Nat

namespace CatLayout

/-- Shape of one parent occurrence. -/
@[expose]
def parentShape (layout : CROWN.CatLayout) (parent : Fin layout.lengths.length) : Shape :=
  layout.leading ++ layout.lengths.get parent :: layout.trailing

/-- Shape of the concatenated output. -/
@[expose]
def outputShape (layout : CROWN.CatLayout) : Shape :=
  layout.leading ++ layout.lengths.sum :: layout.trailing

/-- Bijection between parent scalar coordinates and concatenated scalar coordinates. -/
@[expose]
def flatEquiv (layout : CROWN.CatLayout) :
    ((parent : Fin layout.lengths.length) × Fin (layout.parentShape parent).size) ≃
      Fin layout.outputShape.size :=
  (Equiv.sigmaCongrRight fun parent =>
    (Shape.Coord.equivFin (layout.parentShape parent)).symm).trans <|
    (Shape.Coord.concatEquiv
      layout.leading layout.trailing layout.lengths).trans <|
      Shape.Coord.equivFin layout.outputShape

/-- Read every output from its unique parent coordinate, without scalar arithmetic. -/
@[expose]
def cat (layout : CROWN.CatLayout)
    (values : (parent : Fin layout.lengths.length) →
      Tensor α [(layout.parentShape parent).size]) :
    Tensor α [layout.outputShape.size] :=
  Tensor.ofFn fun i =>
    let source := layout.flatEquiv.symm i
    Tensor.getScalar (values source.1) source.2

/-- Pull output coefficients back to one parent occurrence using the same coordinate bijection. -/
@[expose]
def split (layout : CROWN.CatLayout) (value : Tensor α [layout.outputShape.size])
    (parent : Fin layout.lengths.length) : Tensor α [(layout.parentShape parent).size] :=
  Tensor.ofFn fun i => Tensor.getScalar value (layout.flatEquiv ⟨parent, i⟩)

/-- Concatenate flat values after checking every parent payload length. -/
@[expose]
def catValues? (layout : CROWN.CatLayout) (values : Array (FlatTensor α)) :
    Option (FlatTensor α) := do
  unless values.size == layout.lengths.length do failure
  let inputs : Fin layout.lengths.length → FlatTensor α ←
    Tensor.sequenceFinM fun parent => values[parent.val]?
  if h : ∀ parent, (inputs parent).shape = (layout.parentShape parent).size then
    let tensors := fun parent => h parent ▸ (inputs parent).tensor
    pure ⟨layout.outputShape.size, layout.cat tensors⟩
  else
    none

end CatLayout

/-- Concatenate interval endpoints through the value coordinate map, without rounding. -/
@[expose]
def Box.cat? (layout : CROWN.CatLayout) (boxes : Array (FlatBox α)) :
    Option (FlatBox α) := do
  unless boxes.size == layout.lengths.length do failure
  let inputs : Fin layout.lengths.length → FlatBox α ←
    Tensor.sequenceFinM fun parent => boxes[parent.val]?
  if h : ∀ parent, (inputs parent).dim = (layout.parentShape parent).size then
    pure
      ⟨layout.outputShape.size,
        layout.cat fun parent => h parent ▸ (inputs parent).box.lo,
        layout.cat fun parent => h parent ▸ (inputs parent).box.hi⟩
  else
    none

namespace Graph

/-- Default inhabitant for `FlatBox` (a 0-dimensional box at `0`). -/
instance : Inhabited (FlatBox α) where
  default :=
    ⟨0,
      Tensor.full (α := α) (.dim 0 .scalar) 0,
      Tensor.full (α := α) (.dim 0 .scalar) 0⟩

end Graph

namespace Interval

/-- Interval multiplication: bounds on the product of a value in `I` and a value in `J`. The result
  runs from the least to the greatest of the four corner products, each rounded in its own
  direction, so `[-1, 2]` times `[-3, 1]` gives `[-6, 3]`.
  `Interval.mul_encloses` proves the enclosure at a lawful scalar. -/
@[expose] def mul (I J : Interval α) : Interval α :=
  ⟨Context.minimum (Context.minimum (mulDown I.lo J.lo) (mulDown I.lo J.hi))
      (Context.minimum (mulDown I.hi J.lo) (mulDown I.hi J.hi)),
    Context.maximum (Context.maximum (mulUp I.lo J.lo) (mulUp I.lo J.hi))
      (Context.maximum (mulUp I.hi J.lo) (mulUp I.hi J.hi))⟩

end Interval

namespace Box

/-- Interval sum of two boxes of one shape: the lower endpoints summed rounded down and the upper
endpoints summed rounded up. -/
@[expose] protected def add {s : Shape} (B₁ B₂ : Box α s) : Box α s :=
  ⟨Tensor.zipWith BoundOps.addDown B₁.lo B₂.lo, Tensor.zipWith BoundOps.addUp B₁.hi B₂.hi⟩

/-- Interval difference of two boxes of one shape, rounded outward: `[l₁ - u₂, u₁ - l₂]`. -/
@[expose] protected def sub {s : Shape} (B₁ B₂ : Box α s) : Box α s :=
  ⟨Tensor.zipWith BoundOps.subDown B₁.lo B₂.hi, Tensor.zipWith BoundOps.subUp B₁.hi B₂.lo⟩

/-- Interval product of two vector boxes of one length, with the four endpoint products of
`CROWN.Interval.mul` at each coordinate. -/
@[expose] protected def mul {n : Nat} (B₁ B₂ : Box α [n]) : Box α [n] :=
  let product (i : Fin n) : Interval α :=
    Interval.mul ⟨B₁.lo.getScalar i, B₁.hi.getScalar i⟩ ⟨B₂.lo.getScalar i, B₂.hi.getScalar i⟩
  ⟨Tensor.ofFn fun i => (product i).lo, Tensor.ofFn fun i => (product i).hi⟩

/-- Bounds on `max x y` over two boxes of one shape, with the bound scalar's `max` at both
endpoints. -/
@[expose] protected def maximum {s : Shape} (B₁ B₂ : Box α s) : Box α s :=
  ⟨Tensor.zipWith Max.max B₁.lo B₂.lo, Tensor.zipWith Max.max B₁.hi B₂.hi⟩

/-- Bounds on `min x y` over two boxes of one shape, with the bound scalar's `min` at both
endpoints. -/
@[expose] protected def minimum {s : Shape} (B₁ B₂ : Box α s) : Box α s :=
  ⟨Tensor.zipWith Min.min B₁.lo B₂.lo, Tensor.zipWith Min.min B₁.hi B₂.hi⟩

end Box

omit [Context α] [BoundOps α] in
/-- `op` on two flat boxes of one length, and none when the lengths differ. The binary transfers of
the bound passes (`Box.add`, `Box.sub`, `Box.mul`, `Box.maximum`, `Box.minimum`) align their
operands with it. -/
@[expose] def FlatBox.zip? (op : ∀ {n : Nat}, Box α [n] → Box α [n] → Box α [n])
    (B₁ B₂ : FlatBox α) : Option (FlatBox α) :=
  if h : B₂.dim = B₁.dim then some ⟨B₁.dim, op B₁.box (B₂.cast h)⟩ else none

/-- Sum all coordinates of a flat box with directed accumulation. -/
@[expose]
def Box.sum (B : FlatBox α) : FlatBox α :=
  let lo := (List.finRange B.dim).foldl (fun acc i =>
    BoundOps.addDown acc (B.box.lo.getScalar i)) 0
  let hi := (List.finRange B.dim).foldl (fun acc i =>
    BoundOps.addUp acc (B.box.hi.getScalar i)) 0
  ⟨1,
    Tensor.full (α := α) (.dim 1 .scalar) lo,
    Tensor.full (α := α) (.dim 1 .scalar) hi⟩

/-- Apply ReLU to both endpoints of a `FlatBox` (monotone activation, so endpoints suffice). It uses
`Activation.relu`, the backend's ReLU. -/
@[expose]
public def FlatBox.relu (B : FlatBox α) : FlatBox α :=
  ⟨B.dim,
    Tensor.map (fun x => Activation.relu (α := α) x) B.box.lo,
    Tensor.map (fun x => Activation.relu (α := α) x) B.box.hi⟩

namespace Interval

/-- An upper bound of `|x|` for `x` in `[lo, hi]`: the larger of `hi` and `0 - lo` rounded up. -/
@[expose] def absUpper (lo hi : α) : α :=
  Context.maximum (BoundOps.subUp 0 lo) hi

end Interval

/-- Componentwise absolute value bounds using directed negation at negative endpoints. -/
@[expose] protected def FlatBox.abs (B : FlatBox α) : FlatBox α :=
  let lo' := Tensor.ofFn fun i =>
    let l := B.box.lo.getScalar i
    let u := B.box.hi.getScalar i
    if l < 0 then
      if 0 < u then 0 else BoundOps.subDown 0 u
    else
      l
  let hi' := Tensor.ofFn fun i => Interval.absUpper (B.box.lo.getScalar i) (B.box.hi.getScalar i)
  ⟨B.dim, lo', hi'⟩

/-- Apply a scalar interval enclosure coordinatewise to a flat box. -/
@[expose]
def FlatBox.mapEnclosure?
    (enclose : Interval α → Option (Interval α)) (B : FlatBox α) : Option (FlatBox α) := do
  let bounds ← Tensor.sequenceFinM fun i =>
    enclose ⟨B.box.lo.getScalar i, B.box.hi.getScalar i⟩
  let lower : Tensor α [B.dim] := Tensor.ofFn fun i => (bounds i).lo
  let upper : Tensor α [B.dim] := Tensor.ofFn fun i => (bounds i).hi
  pure ⟨B.dim, lower, upper⟩

namespace FlatBox

/-- Componentwise square-root bounds using the scalar backend's domain checks.

The supplied real and native-float backends clamp negative lower endpoints to zero and reject
wholly negative intervals. A backend may also reject an operation it does not support. -/
@[expose]
def sqrt? [NonlinearBoundOps α] (B : FlatBox α) : Option (FlatBox α) :=
  FlatBox.mapEnclosure? (α := α) NonlinearBoundOps.sqrtBounds B

end FlatBox

/-- `safeLogSoftplus` bounds with one shared scalar epsilon interval.

The epsilon parent must contain one scalar. Keeping this check here makes direct graph construction
follow the same contract as the typed builder and IR shape inference. -/
@[expose]
def FlatBox.safeLogSoftplus? [NonlinearBoundOps α] (B epsilon : FlatBox α) : Option (FlatBox α) :=
  if h : epsilon.dim = 1 then
    let zero : Fin epsilon.dim := ⟨0, by omega⟩
    FlatBox.mapEnclosure? (α := α)
      (fun I => NonlinearBoundOps.safeLogSoftplusBounds I
        ⟨epsilon.box.lo.getScalar zero, epsilon.box.hi.getScalar zero⟩) B
  else
    none

/-- `Op.softplus` bounds at the smooth tail with one shared scalar `beta` interval: at every
coordinate the softplus bounds of `x` (`NonlinearBoundOps.softplusBounds`) when both endpoints of
`beta` are one, and otherwise the softplus bounds of `x * beta` (`Interval.mul`) divided by `beta`
(`NonlinearBoundOps.divBounds`), so at any other `beta` a scalar whose division bounds are `none`,
as under `NonlinearBoundOps.conservative`, gives no box. The `beta` parent must contain one
scalar. -/
@[expose]
def FlatBox.softplusWith? [NonlinearBoundOps α] (B beta : FlatBox α) : Option (FlatBox α) :=
  if h : beta.dim = 1 then
    let zero : Fin beta.dim := ⟨0, by omega⟩
    let J : Interval α := ⟨beta.box.lo.getScalar zero, beta.box.hi.getScalar zero⟩
    if J.lo == 1 && J.hi == 1 then
      FlatBox.mapEnclosure? (α := α) NonlinearBoundOps.softplusBounds B
    else
      FlatBox.mapEnclosure? (α := α)
        (fun I => (NonlinearBoundOps.softplusBounds (Interval.mul I J)).bind
          (NonlinearBoundOps.divBounds · J)) B
  else
    none

namespace FlatBox

/-- Componentwise reciprocal bounds. The real and native-float backends give `none` when some
coordinate interval contains zero, as an endpoint or inside. -/
@[expose]
def reciprocal? [NonlinearBoundOps α] (B : FlatBox α) : Option (FlatBox α) :=
  FlatBox.mapEnclosure? (α := α)
    (fun I => NonlinearBoundOps.divBounds (.point 1) I) B

end FlatBox

/-- The box of `-x` for `x` in `B`: `0 - B.hi` rounded down below and `0 - B.lo` rounded up above,
since `LawfulBoundOps` does not assume an exact negation (`FlatBox.neg_encloses`). -/
@[expose] def FlatBox.neg (B : FlatBox α) : FlatBox α :=
  ⟨B.dim,
    Tensor.map (fun x => BoundOps.subDown 0 x) B.box.hi,
    Tensor.map (fun x => BoundOps.subUp 0 x) B.box.lo⟩

namespace Interval

/-- Directed bounds on `x * x` for `x` in `I`: below, `0` when `I.lo ≤ 0 ≤ I.hi` and otherwise
the smaller downward-rounded endpoint square, and above, the larger upward-rounded endpoint square.
`Interval.square_encloses` proves the enclosure. -/
@[expose] def square (I : Interval α) : Interval α :=
  ⟨if !(decide (0 < I.lo)) && !(decide (I.hi < 0)) then 0
    else Context.minimum (mulDown I.lo I.lo) (mulDown I.hi I.hi),
   Context.maximum (mulUp I.lo I.lo) (mulUp I.hi I.hi)⟩

end Interval

/--
Componentwise square of an interval box: `Interval.square` at each coordinate.

The body is exposed because `FlatBox.square_dim` and `FlatBox.square_encloses`
unfold it to prove that it keeps the dimension and encloses the square of each coordinate.
-/
@[expose] def FlatBox.square (B : FlatBox α) : FlatBox α :=
  ⟨B.dim,
    Tensor.ofFn fun i => (Interval.square ⟨B.box.lo.getScalar i, B.box.hi.getScalar i⟩).lo,
    Tensor.ofFn fun i => (Interval.square ⟨B.box.lo.getScalar i, B.box.hi.getScalar i⟩).hi⟩

end TorchLean.CROWN

namespace TorchLean.Tensor
open TorchLean.CROWN
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

/-- Reinterpret a flattened tensor as shape `s` when the element counts agree. -/
@[expose] def unflattenVector {s : Shape} (dim : Nat) (t : Tensor α [dim]) (h : dim =
  Shape.size s) :
    Tensor α s :=
  let t' : Tensor α [Shape.size s] :=
    Tensor.castShape t (congrArg (fun k => Shape.dim k Shape.scalar) h)
  Tensor.reshape (α := α) t' s (Shape.size_vector _)

end TorchLean.Tensor

namespace TorchLean.CROWN
open TorchLean.Tensor
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]
open BoundOps
open Graph

/-!
## Softmax IBP

The box of a softmax along any axis, with or without a mask, reads only the mask: an entry the mask
blocks has weight zero, the one allowed entry of its fiber has weight one, and every other entry
lies in `[0, 1]`. The bounds evaluate no `exp` or division, so they hold for executable endpoint
types whose `BoundOps` instance covers only directed arithmetic. A tighter transfer rule requires
separately certified directed bounds for transcendental operations.
-/

/-- The number of entries `allowed` allows on each fiber along `dim`, at the coordinates of the
other axes. -/
@[expose]
def FlatBox.allowedCounts {s : Shape} (dim : Fin s.rank) (allowed : Tensor Bool s) :
    Tensor Nat (s.eraseIdx dim) :=
  Tensor.ofCoordFn fun r => (List.finRange (s.axisSize dim)).countP fun j =>
    allowed ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, r))

/-- The box of the softmax of a tensor of shape `s` along `dim` where `mask` allows (`none` allows
every entry), on the flattened tensor. The allowed entries of each fiber are counted once. -/
@[expose]
def FlatBox.softmax (s : Shape) (dim : Fin s.rank) (mask : Option (Tensor Bool s)) :
    FlatBox α :=
  let allowed := mask.getD (Tensor.full s true)
  let counts := FlatBox.allowedCounts dim allowed
  let lo : Tensor α s := Tensor.ofCoordFn fun c =>
    if allowed c && counts (Shape.Coord.axisEquiv dim (shape := s) c).2 == 1 then 1 else 0
  let hi : Tensor α s := Tensor.ofCoordFn fun c => if allowed c then 1 else 0
  ⟨s.size, lo.reshape [_] (Shape.size_vector _).symm, hi.reshape [_] (Shape.size_vector _).symm⟩

namespace Graph

/-!
## LayerNorm interval propagation

Normalization acts independently on each row of the configured trailing shape. Its directed
transfer bounds the mean, variance, stabilized denominator, and affine scale and bias.
-/

end Graph

namespace Interval

/--
Checks an interval before a nonlinear transfer uses it: the result is the interval itself when the
upper endpoint is not below the lower one and the backend reports neither endpoint as a NaN or an
infinity (`Algebraic.isNaN`, `Algebraic.isInf`), and `none` otherwise. The policy is the backend's:
an IEEE format rejects its exceptional values, and `ℝ` has none.
-/
@[expose] def ofFiniteEndpoints? (I : Interval α) : Option (Interval α) :=
  if !(decide (I.hi < I.lo)) && !Algebraic.isNaN I.lo && !Algebraic.isInf I.lo &&
      !Algebraic.isNaN I.hi && !Algebraic.isInf I.hi then
    some I
  else
    none

omit [Storage α] [BoundOps α] in
/-- A successful finite-bounds check returns its input endpoints unchanged. -/
theorem ofFiniteEndpoints?_eq_of_eq_some {input output : Interval α}
    (h : Interval.ofFiniteEndpoints? input = some output) : input = output := by
  unfold Interval.ofFiniteEndpoints? at h
  split at h
  · exact Option.some.inj h
  · contradiction

/-- The count `n` in an interval: `n` ones added to zero, rounding down and rounding up. -/
@[expose] def ofNat (n : Nat) : Interval α :=
  (List.range n).foldl (fun b _ => ⟨BoundOps.addDown b.lo 1, BoundOps.addUp b.hi 1⟩) ⟨0, 0⟩

/-- Directed mean bounds for one nonempty row. The denominator encloses the real row
length, including lengths that the scalar format cannot represent. -/
@[expose] def mean? [NonlinearBoundOps α] {n : Nat}
    (bounds : Fin n → Interval α) : Option (Interval α) := do
  if n = 0 then none else do
    let (sumLo, sumHi, countLo, countHi) :=
      (List.finRange n).foldl (fun (lo, hi, countLo, countHi) i =>
        (addDown lo (bounds i).lo, addUp hi (bounds i).hi,
         addDown countLo 1, addUp countHi 1)) (0, 0, 0, 0)
    let _ ← Interval.ofFiniteEndpoints? ⟨sumLo, sumHi⟩
    let _ ← Interval.ofFiniteEndpoints? ⟨countLo, countHi⟩
    let result ← NonlinearBoundOps.divBounds ⟨sumLo, sumHi⟩ ⟨countLo, countHi⟩
    Interval.ofFiniteEndpoints? result

end Interval

namespace FlatBox
open TorchLean.CROWN.Graph

end FlatBox

namespace Box

/-- Average a nonempty flat box, enclosing both the sum and the exact coordinate count. -/
@[expose] def mean? [NonlinearBoundOps α] (B : FlatBox α) : Option (FlatBox α) := do
  let mean ← Interval.mean? fun i => ⟨B.box.lo.getScalar i, B.box.hi.getScalar i⟩
  pure ⟨1, Tensor.full [1] mean.lo, Tensor.full [1] mean.hi⟩

end Box

/--
Directed bounds for one LayerNorm row, given its affine parameters `gamma` and `beta`.

The order is that of `Tensor.layerNorm` without its scale: center the input, center again inside
`var`, square, average, clamp variance to zero, add epsilon, take a square root, and divide the
once-centered values by it. Over the reals, dividing each centered row by its scale first, as
`Tensor.layerNorm` does, changes nothing. Each coordinate is then multiplied by its gamma, which
swaps the interval endpoints when gamma is negative, and shifted by its beta.

Epsilon must be finite and positive, the row endpoints finite and ordered, and the affine
parameters finite. Division and square root use the selected nonlinear backend, and an invalid or
nonfinite intermediate interval gives `none`. `LayerNorm.row?_encloses` proves that the
bounds enclose the real row under the backend's arithmetic laws. Whether a native floating-point
LayerNorm lands in the box is a separate numerical question.

We kept each step to plain interval arithmetic, so a coordinate and the row mean are bounded
independently. With two coordinates in `[0, 1]` the centered interval is `[-1, 1]`, while
`x₁ - (x₁ + x₂) / 2` ranges over `[-1/2, 1/2]`.
-/
@[expose] def LayerNorm.row? [NonlinearBoundOps α] {n : Nat}
    (lo hi gamma beta : Tensor α [n]) (epsilon : α) :
    Option (Tensor α [n] × Tensor α [n]) := do
  let _ ← Interval.ofFiniteEndpoints? (.point epsilon)
  if !(epsilon > 0) then none else do
    let _ ← Tensor.sequenceFinM fun i : Fin n => do
      let _ ← Interval.ofFiniteEndpoints? ⟨lo.getScalar i, hi.getScalar i⟩
      let _ ← Interval.ofFiniteEndpoints? (.point (gamma.getScalar i))
      Interval.ofFiniteEndpoints? (.point (beta.getScalar i))
    let mean ← Interval.mean? fun i => ⟨lo.getScalar i, hi.getScalar i⟩
    let centeredLo := Tensor.ofFn fun i => BoundOps.subDown (lo.getScalar i) mean.hi
    let centeredHi := Tensor.ofFn fun i => BoundOps.subUp (hi.getScalar i) mean.lo
    let _ ← Tensor.sequenceFinM fun i : Fin n =>
      Interval.ofFiniteEndpoints? ⟨centeredLo.getScalar i, centeredHi.getScalar i⟩
    let centerMean ← Interval.mean? fun i => ⟨centeredLo.getScalar i, centeredHi.getScalar i⟩
    let recenteredLo :=
      Tensor.ofFn fun i => BoundOps.subDown (centeredLo.getScalar i) centerMean.hi
    let recenteredHi :=
      Tensor.ofFn fun i => BoundOps.subUp (centeredHi.getScalar i) centerMean.lo
    let _ ← Tensor.sequenceFinM fun i : Fin n =>
      Interval.ofFiniteEndpoints? ⟨recenteredLo.getScalar i, recenteredHi.getScalar i⟩
    let squaredLo := Tensor.ofFn fun i =>
      (Interval.square ⟨recenteredLo.getScalar i, recenteredHi.getScalar i⟩).lo
    let squaredHi := Tensor.ofFn fun i =>
      (Interval.square ⟨recenteredLo.getScalar i, recenteredHi.getScalar i⟩).hi
    let variance ← Interval.mean? fun i => ⟨squaredLo.getScalar i, squaredHi.getScalar i⟩
    let stabilized ← Interval.ofFiniteEndpoints?
      ⟨BoundOps.addDown (Context.maximum variance.lo 0) epsilon,
       BoundOps.addUp (Context.maximum variance.hi 0) epsilon⟩
    let denominator ←
      NonlinearBoundOps.sqrtBounds
          ⟨Context.maximum stabilized.lo 0, Context.maximum stabilized.hi 0⟩ >>=
        Interval.ofFiniteEndpoints?
    if !(denominator.lo > 0) then none else do
      let bounds ← Tensor.sequenceFinM fun i : Fin n => do
        let quotient ←
          NonlinearBoundOps.divBounds ⟨centeredLo.getScalar i, centeredHi.getScalar i⟩
            denominator >>= Interval.ofFiniteEndpoints?
        let scale := gamma.getScalar i
        let scaled ← Interval.ofFiniteEndpoints?
          ⟨Context.minimum (BoundOps.mulDown quotient.lo scale)
              (BoundOps.mulDown quotient.hi scale),
           Context.maximum (BoundOps.mulUp quotient.lo scale) (BoundOps.mulUp quotient.hi scale)⟩
        Interval.ofFiniteEndpoints?
          ⟨BoundOps.addDown scaled.lo (beta.getScalar i),
           BoundOps.addUp scaled.hi (beta.getScalar i)⟩
      pure (Tensor.ofFn fun i => (bounds i).lo, Tensor.ofFn fun i => (bounds i).hi)

namespace Graph

-- Casting helpers for dependent shapes
end Graph
end TorchLean.CROWN

namespace TorchLean.Linear
open TorchLean.CROWN
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

/-- Cast the output dimension of an affine map across a proven equality. -/
@[expose]
def castOutput {n m m' : Nat}
  (h : m = m') (a : Linear α n m) : Linear α n m' :=
  { weight :=
      Tensor.castShape a.weight (congrArg (fun k => Shape.dim k (Shape.dim n Shape.scalar)) h)
    bias := Tensor.castShape a.bias (congrArg (fun k => Shape.dim k Shape.scalar) h) }

end TorchLean.Linear

namespace TorchLean.Tensor

variable {α : Type} [Storage α]

/--
Cast a dim-scalar tensor across an equality of dimensions.

It is an `abbrev`, so it unfolds at reducible transparency in the `simp`-based soundness proofs.
-/
abbrev castDim {n n' : Nat}
    (h : n = n') (t : Tensor α [n]) : Tensor α [n'] :=
  Tensor.castShape t (congrArg (fun k => Shape.dim k Shape.scalar) h)

/-- Casting a flat vector tensor along an equality from a dimension to itself changes no data. -/
@[simp] theorem castDim_self {n : Nat}
    (h : n = n) (t : Tensor α [n]) :
    Tensor.castDim (α := α) h t = t := by
  exact Tensor.castShape_self t _

/-- Reading a dimension cast reads the source at the cast index. -/
theorem getScalar_castDim {n n' : Nat} (h : n = n') (t : Tensor α [n]) (i : Fin n') :
    Tensor.getScalar (Tensor.castDim (α := α) h t) i = Tensor.getScalar t (Fin.cast h.symm i) := by
  cases h
  simp [Tensor.castDim]

end TorchLean.Tensor

namespace TorchLean.CROWN

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

open BoundOps

/-- Row `r` of a flat box laid out as rows of `width` entries: entries `r * width + j` for
`j < width`. A read past the end of the box is `0` at both endpoints. -/
@[expose]
public def FlatBox.row (B : FlatBox α) (width r : Nat) : Box α (.dim width .scalar) :=
  { lo := Tensor.ofFn fun j : Fin width => getAtOrZero B.box.lo [r * width + j.val]
    hi := Tensor.ofFn fun j : Fin width => getAtOrZero B.box.hi [r * width + j.val] }

/-- The flat box of `rows` rows of `width` entries, row `r` from `rowBox r`: entry `r * width + j`
is entry `j` of `rowBox r`. Each row box is computed once. -/
@[expose]
public def FlatBox.ofRows (rows width : Nat) (rowBox : Fin rows → Box α (.dim width .scalar)) :
    FlatBox α :=
  let table := Array.ofFn rowBox
  let rowOf (k : Fin (rows * width)) : Box α (.dim width .scalar) :=
    table[k.divNat.val]'(by simp only [table, Array.size_ofFn]; exact k.divNat.isLt)
  ⟨rows * width,
    Tensor.ofFn fun k => (rowOf k).lo.getScalar k.modNat,
    Tensor.ofFn fun k => (rowOf k).hi.getScalar k.modNat⟩

/-- Interval propagation through the linear layer `p` at each of `rows` rows. The input box has
`rows` rows of `p.inDim` entries and the result `rows` rows of `p.outDim` entries; row `r` of the
result is `IBP.linear` of row `r` of the input with the bias as a point box. The result is `none`
when the input width is not `rows * p.inDim`. -/
@[expose]
public def FlatBox.linear? (p : SomeLinear α) (rows : Nat) (Xin : FlatBox α) :
    Option (FlatBox α) :=
  if Xin.dim = rows * p.inDim then
    some (FlatBox.ofRows rows p.outDim fun r => p.layer.evalOnBox (Xin.row p.inDim r.val))
  else none

end TorchLean.CROWN

namespace TorchLean.Linear
open TorchLean.CROWN
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

/-- The bias of a linear map at each of `rows` rows, flattened row-major. Over `ℝ` this is the
value of a linear node whose input extent is empty (the IR adds the bias to an empty sum). -/
@[expose]
public def repeatBias {m : Nat} (b : Tensor α [m]) (rows : Nat) : Tensor α [rows * m] :=
  Tensor.ofFn fun k => b.getScalar (Fin.modNat k)

end TorchLean.Linear

namespace TorchLean.CROWN
open TorchLean.Tensor
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]
open BoundOps

section Nonlinear

variable [NonlinearBoundOps α]

/-- Enclose real SiLU by multiplying the input box and its sigmoid enclosure.

The result encloses the real function, and it says nothing about the rounding error of a native
SiLU kernel.
-/
@[expose] def FlatBox.silu? (input : FlatBox α) : Option (FlatBox α) := do
  let gate ← FlatBox.mapEnclosure? NonlinearBoundOps.sigmoidBounds input
  FlatBox.zip? Box.mul input gate

end Nonlinear

namespace Graph

namespace Refinement

omit [BoundOps α] in
/-- Split one coordinate at a shared boundary, leaving every other endpoint unchanged. -/
@[expose] def splitAt (box : FlatBox α) (axis : Fin box.dim) (cut : α) : FlatBox α × FlatBox α :=
  ({ box with box.hi := Tensor.ofFn fun i => if i = axis then cut else box.box.hi.getScalar i },
   { box with box.lo := Tensor.ofFn fun i => if i = axis then cut else box.box.lo.getScalar i })

end Refinement

end Graph

end TorchLean.CROWN

namespace TorchLean.CROWN.FlatBox

variable {α : Type} [Storage α] [Context α]

open Box (isOrdered)

/-- The two ways `combine` combines boxes entry by entry. -/
inductive Combine where
  /-- The hull: the lesser lower and the greater upper endpoint. -/
  | hull
  /-- The intersection: the greater lower and the lesser upper endpoint. -/
  | meet
  deriving DecidableEq, Repr

/-- Why `combine` returns no box. -/
inductive CombineError where
  /-- The boxes have `a` and `b` entries. -/
  | mismatch (a b : Nat)
  /-- An entry of the result has its lower endpoint above its upper one or a NaN endpoint. -/
  | unordered
  deriving DecidableEq, Repr

/-- The endpoint of an entry of `combine mode` from the endpoints `x` and `y` of the two boxes:
`hull x y` for the hull, and for the intersection `meet x y`, or the one that is not a NaN where the
other is, since a NaN endpoint bounds nothing. -/
@[expose]
def Combine.endpoint (mode : Combine) (hull meet : α → α → α) (x y : α) : α :=
  match mode with
  | .hull => hull x y
  | .meet => if Algebraic.isNaN x then y else if Algebraic.isNaN y then x else meet x y

/-- The hull or the intersection of boxes `a` and `b` of one width, entry by entry through the IEEE
`Context.minimum` and `Context.maximum` (`Combine.endpoint`). Boxes of different widths give
`.mismatch`. A result with an entry that `CROWN.Box.isOrdered` rejects gives `.unordered`:
an intersection of boxes that are disjoint or both NaN there, or a hull of boxes one of which has a
NaN endpoint there. So no NaN endpoint disappears into a hull. -/
@[expose]
def combine (mode : Combine) (a b : FlatBox α) : Except CombineError (FlatBox α) :=
  if h : b.dim = a.dim then
    let result : FlatBox α :=
      ⟨a.dim,
        Tensor.ofFn fun i => mode.endpoint Context.minimum Context.maximum
          (a.box.lo.getScalar i) (b.box.lo.getScalar (Fin.cast h.symm i)),
        Tensor.ofFn fun i => mode.endpoint Context.maximum Context.minimum
          (a.box.hi.getScalar i) (b.box.hi.getScalar (Fin.cast h.symm i))⟩
    if isOrdered result.box.lo result.box.hi then .ok result else .error .unordered
  else .error (.mismatch a.dim b.dim)

end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Graph

variable {α : Type} [Storage α] [Context α]

namespace Refinement

open Box (isOrdered)

/-- Whether the interval `[lo, hi]` is wider than `[lo', hi']`, for finite ordered endpoints. A
width is the rounded difference `s = hi - lo` and its error `b - (s - a)`, where `a` is the one of
`hi` and `-lo` of the larger magnitude and `b` the other: Dekker's Fast2Sum (T. J. Dekker, "A
floating-point technique for extending the available precision", Numer. Math. 18, 1971; Knuth,
TAOCP vol. 2, §4.2.2). In a binary format rounding to nearest with subnormals, where `s` is finite,
`s - a` and the error are exact, so neither overflows, and the error is that of `s` (Boldo,
Graillat and Muller, "On the robustness of the 2Sum and Fast2Sum algorithms", ACM TOMS 44, 2017,
treat their underflow and overflow). The rounded widths decide where they differ, since rounding is
monotone, and their errors where they are equal, so the comparison is exact. A width that
overflows to an infinity is wider than a finite one, and two that overflow compare in the same way
by the half widths `hi / 2 - lo / 2`. Both endpoints of an overflowing width are normal, so in the
IEEE interchange formats halving them is exact, the half widths are finite, and that comparison is
exact too. -/
def wider (lo hi lo' hi' : α) : Bool :=
  let fastTwoSum (a b : α) : α × α :=
    let s := a + b
    (s, b - (s - a))
  let width (lo hi : α) : α × α :=
    if Algebraic.abs hi < Algebraic.abs lo then fastTwoSum (-lo) hi else fastTwoSum hi (-lo)
  let exceeds (w w' : α × α) : Bool := w'.1 < w.1 || (w.1 == w'.1 && w'.2 < w.2)
  let first := width lo hi
  let second := width lo' hi'
  if Algebraic.isInf first.1 then
    !Algebraic.isInf second.1 ||
      exceeds (width (lo / 2) (hi / 2)) (width (lo' / 2) (hi' / 2))
  else !Algebraic.isInf second.1 && exceeds first second

/-- Split the widest coordinate (`wider`) that has a representable interior midpoint, the first of
the widest.

Halving both endpoints before adding them keeps the midpoint `lo / 2 + hi / 2` finite whenever the
endpoints are. The strict checks `lo < cut` and `cut < hi` reject stagnation, unordered values and
infinite midpoints. A box with no such coordinate, or with reversed or unordered endpoints, gives
`none`, and no epsilon perturbation of its domain forces a split.
-/
def split? (box : FlatBox α) : Option (FlatBox α × FlatBox α) := Id.run do
  if !isOrdered box.box.lo box.box.hi then return none
  let mut best : Option (Fin box.dim × α × α × α) := none
  for i in List.finRange box.dim do
    let lo := box.box.lo.getScalar i
    let hi := box.box.hi.getScalar i
    let cut := lo / 2 + hi / 2
    if lo < cut && cut < hi then
      match best with
      | none => best := some (i, cut, lo, hi)
      | some (_, _, oldLo, oldHi) =>
        if wider lo hi oldLo oldHi then best := some (i, cut, lo, hi)
  return best.map fun (i, cut, _) => splitAt box i cut

/-- Refine any box-to-box enclosure procedure using at most `budget` binary splits.

The two halves of a split share the remaining budget, so there are at most `2 * budget + 1` calls
to `bound` and the budget counts work over the whole split tree. Zero budget returns
`enclose input`. When both halves succeed, the hull of their results is intersected with
`enclose input`, or used alone when `enclose input` is `none`. A failed half, a dimension mismatch
or an invalid hull or intersection falls back to `enclose input`, and one successful half never
stands in for the whole input domain.
-/
def bound (enclose : FlatBox α → Option (FlatBox α)) (input : FlatBox α)
    (budget : Nat) : Option (FlatBox α) :=
  let baseline := enclose input
  match budget with
  | 0 => baseline
  | remaining + 1 =>
    match split? input with
    | none => baseline
    | some (left, right) =>
      let leftBudget := remaining / 2
      let rightBudget := remaining - leftBudget
      match bound enclose left leftBudget, bound enclose right rightBudget with
      | some a, some b =>
        match a.combine .hull b with
        | .error _ => baseline
        | .ok hull =>
          match baseline with
          | none => some hull
          | some original => (original.combine .meet hull).toOption.or baseline
      | _, _ => baseline
termination_by budget
decreasing_by
  all_goals have := Nat.div_le_self remaining 2
  all_goals omega

/-- With zero budget, `bound enclose input` is `enclose input`. -/
@[simp] theorem bound_zero (enclose : FlatBox α → Option (FlatBox α)) (input : FlatBox α) :
    bound enclose input 0 = enclose input := by
  rw [bound]

end Refinement

end TorchLean.CROWN.Graph
