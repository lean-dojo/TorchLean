/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.FromFloat
public import TorchLean.Tensor.Random
public import TorchLean.Tensor.Constructors
public import TorchLean.Tensor.Literal
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff

/-!
# Deterministic parameter initialization

Pure, reproducible initializers for TorchLean tensors. A scheme draws `Float` samples, and
`tensor` converts each sample once through the element type's `FromFloat` instance. These
definitions are used when building model parameters before they enter a runtime session.
`Init.Source.toParam` allocates parameters, on the host or on CUDA, from these samples, each
rounded once to the parameter's format.

The formulas follow the corresponding PyTorch initializers:

* `Scheme.xavierUniform` uses the Glorot bound `sqrt (6 / (fanIn + fanOut))`.
* `Scheme.kaimingUniform` uses the ReLU-oriented He bound `sqrt (6 / fanIn)`.
* `Scheme.xavierOf` is Xavier uniform with the fans PyTorch reads off a weight's shape, the
  default of the convolution layers.

References:

* Glorot and Bengio, *Understanding the difficulty of training deep feedforward neural networks*,
  AISTATS 2010.
* He et al., *Delving Deep into Rectifiers*, ICCV 2015.
* PyTorch initialization reference: https://pytorch.org/docs/stable/nn.init.html
-/

@[expose] public section

namespace TorchLean
namespace Init

open TorchLean.Tensor

/-- A deterministic initialization scheme whose samples are `Float` values. -/
inductive Scheme where
  | zeros
  | ones
  | uniform (lo hi : Float)
  | normal (mean std : Float)
  | xavierUniform (fanIn fanOut : Nat)
  | kaimingUniform (fanIn : Nat)
  deriving Repr

/-- Xavier uniform for a weight of shape `shape`, with PyTorch's fans
(`torch.nn.init._calculate_fan_in_and_fan_out`): the receptive field is the product of the axes
after the second, the fan in is the second axis times it and the fan out the first axis times it.
A matrix `[out, in]` gets `xavierUniform in out`, the linear layers' default; a convolution weight
`[out, in / groups, kernel...]` gets fan in `in / groups * kernel` and fan out `out * kernel`. A
shape of rank below two counts its missing axes as one. -/
def Scheme.xavierOf (shape : List Nat) : Scheme :=
  let receptive := (shape.drop 2).prod
  .xavierUniform (shape.getD 1 1 * receptive) (shape.headD 1 * receptive)

/-- A matrix's `xavierOf` is the linear layers' `xavierUniform in out`. -/
@[simp] theorem Scheme.xavierOf_matrix (out inputs : Nat) :
    Scheme.xavierOf [out, inputs] = .xavierUniform inputs out := by
  simp [Scheme.xavierOf]

/-- Check the parameter domains of a declared initialization scheme. -/
def Scheme.validate : Scheme → Except String Unit
  | .zeros
  | .ones
  | .xavierUniform _ _
  | .kaimingUniform _ =>
      pure ()
  | .uniform lo hi => do
      unless lo.isFinite && hi.isFinite do
        throw "initialization: uniform bounds must be finite"
      unless lo ≤ hi do
        throw "initialization: uniform lower bound must not exceed the upper bound"
  | .normal mean std => do
      unless mean.isFinite && std.isFinite do
        throw "initialization: normal mean and standard deviation must be finite"
      unless 0.0 ≤ std do
        throw "initialization: normal standard deviation must be nonnegative"

/-- The bound `sqrt (6 / denominator)` for a positive fan, and `0` for a zero fan.

The denominator keeps each scheme's own casting and addition order. When it overflows to
infinity, the ordinary root is zero, and FloatLib then rounds the square root of the exact
rational ratio `6 / fan` without casting the count first. -/
def uniformLimit (fan : Nat) (denominator : Float) : Float :=
  if fan = 0 then 0
  else
    let ordinary := Float.sqrt (6.0 / denominator)
    if ordinary == 0 then
      FloatLib.Floats.ExecFloat.Binary.toFloat <|
        (FloatLib.Floats.ExecFloat.Binary.ofModel
          (FloatLib.Floats.Formats.BinaryInterchange.Model.AlgebraicRounding.sqrtRat
            FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary64 false
            (6 / (fan : Rat))) : FloatLib.Floats.Binary64)
    else ordinary

/--
Xavier/Glorot uniform bound `sqrt (6 / (fanIn + fanOut))`.

A zero total fan has no meaningful random interval and gives `0`, which keeps scheme samples
finite and matches a weight with no elements. A count that overflows binary64 is handled before
the root is rounded, and the root may be representable.
-/
def xavierUniformLimit (fanIn fanOut : Nat) : Float :=
  uniformLimit (fanIn + fanOut) (Float.ofNat fanIn + Float.ofNat fanOut)

/--
Kaiming/He uniform bound `sqrt (6 / fanIn)`.

A zero fan-in uses the degenerate interval `[0, 0]`, avoiding infinities and `NaN` in host and
runtime initialization paths. Overflowing counts use the same exact-root recovery as Xavier.
-/
def kaimingUniformLimit (fanIn : Nat) : Float :=
  uniformLimit fanIn (Float.ofNat fanIn)

/-- The bound `limit` of the symmetric interval `[-limit, limit]` of the Xavier and Kaiming
schemes, and `0` for the others, which do not use it. -/
def Scheme.limit : Scheme → Float
  | .xavierUniform fanIn fanOut => xavierUniformLimit fanIn fanOut
  | .kaimingUniform fanIn => kaimingUniformLimit fanIn
  | _ => 0.0

/-- Return sample `idx` from `sch`, using the counter-based stream determined by `seed`. The Xavier
and Kaiming schemes draw from `[-limit, limit]`, where `limit` is `sch.limit`. The argument holds
that bound with its equation, so a caller drawing many samples, such as `tensor`, computes it once,
and no other bound can be passed.

Uniform sampling uses the affine formula `lo + u * (hi - lo)` on a unit draw `u` unless the span
of two finite bounds overflows. The endpoints are then interpolated separately as
`(1 - u) * lo + u * hi`, which never forms that span.

A draw `d < 2^32` becomes the unit `sampleAt.unit d`, the binary64 quotient of `d` by `2^32`.
Both operands are exactly representable in binary64, so the quotient is the fraction `d / 2^32`
rounded once, which is `Random.sampleUnit d (2^32)` (`sampleAt.unit_eq_randomSampleUnit`). The
normal scheme's standard draw `sampleAt.normal` takes its two uniforms the same way and is
`Random.normalScalar` at `Float` for every key and index (`sampleAt.normal_eq`). So no scheme forms
a rational per sample. -/
def sampleAt (sch : Scheme) (seed idx : Nat)
    (limit : {limit : Float // limit = sch.limit} := ⟨sch.limit, rfl⟩) : Float :=
  let key := Random.keyOf seed 0
  let unit := sampleAt.unit (Random.sampleNat key idx drawCount)
  match sch with
  | .zeros => 0.0
  | .ones => 1.0
  | .uniform lo hi =>
      let width := hi - lo
      if width.isFinite || !(lo.isFinite && hi.isFinite) then lo + unit * width
      else (1.0 - unit) * lo + unit * hi
  | .normal mean std =>
      mean + std * sampleAt.normal key idx
  | .xavierUniform _ _ | .kaimingUniform _ =>
      (-limit.val) + unit * (2.0 * limit.val)
where
  /-- The number of draws a unit is taken from, `2^32`, built once: as a literal the compiled code
  would parse it from its decimal string for every sample. -/
  @[inline] drawCount : Nat := Numeric.HostFloat.drawCount
  /-- The unit of a draw `d`, the binary64 quotient of `d` by `drawCount`
  (`Numeric.HostFloat.unitDraw`). -/
  @[inline] unit (d : Nat) : Float := Numeric.HostFloat.unitDraw d
  /-- The standard normal draw at `idx`: `Random.boxMullerCos` of the units of the draws of `key`
  at `2 * idx` and `2 * idx + 1`, which is `Random.normalScalar key idx` (`normal_eq`). -/
  @[inline] normal (key : UInt64) (idx : Nat) : Float :=
    Random.boxMullerCos (unit (Random.sampleNat key (2 * idx) drawCount))
      (unit (Random.sampleNat key (2 * idx + 1) drawCount))

section Unit

/-- The unit of a draw `d < 2^32` is `Random.sampleUnit d (2^32)`, the fraction `d / 2^32` rounded
once to binary64 (`Numeric.HostFloat.unitDraw_eq`). -/
theorem sampleAt.unit_eq_randomSampleUnit {d : Nat} (hd : d < 2 ^ 32) :
    sampleAt.unit d = Random.sampleUnit d (2 ^ 32) := by
  show Numeric.HostFloat.unitDraw d = _
  simpa [Random.sampleUnit] using Numeric.HostFloat.unitDraw_eq hd

/-- The standard normal draw of the normal scheme is `Random.normalScalar` at `Float`, for every
key and index: both uniforms are draws below `2^32`, whose units are their `Random.sampleUnit`
(`unit_eq_randomSampleUnit`). -/
theorem sampleAt.normal_eq (key : UInt64) (idx : Nat) :
    sampleAt.normal key idx = Random.normalScalar key idx := by
  have hlt (i : Nat) : Random.sampleNat key i sampleAt.drawCount < 2 ^ 32 := by
    unfold Random.sampleNat sampleAt.drawCount Numeric.HostFloat.drawCount
    exact Nat.mod_lt _ (by positivity)
  unfold sampleAt.normal Random.normalScalar
  rw [unit_eq_randomSampleUnit (hlt _), unit_eq_randomSampleUnit (hlt _)]
  rfl

end Unit

/--
Build a tensor from `scheme` in row-major order: flat index `i` receives
`ofFloat (sampleAt scheme seed i)`. The element type and the shape are normally inferred
from the expected tensor type.
-/
def tensor {α : Type} [TorchLean.Storage α] [FromFloat α] {shape : Shape}
    (scheme : Scheme) (seed : Nat := 0) : Tensor α shape :=
  let limit : {limit : Float // limit = scheme.limit} := ⟨scheme.limit, rfl⟩
  Tensor.ofFlatFn fun i => ofFloat (sampleAt scheme seed i.val (limit := limit))

end Init
end TorchLean
