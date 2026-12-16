/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.IEEE754.Native
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Rounding.Runtime
public import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Rational.Conversion
public import FloatLib.Floats.Formats.IEEE754.Native.Representation
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Value.CoreProof
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.StandardModel
public import TorchLean.Tensor.Numeric.Widening -- shake: keep

/-!
# Interchange words, host formats and arithmetic for nested quotient rules

`Word α` maps each value of a binary scalar type to one word of `Word.width α` bits, and every value
is the value of its word. The words of `Float` and `Float32` are their native bits and those of a
configured FloatLib format are its complete encodings. Lean's model of a native float keeps no NaN
payload, so a native NaN word need not be the word of its value.

`HostFloat α` interprets the bit representations of `Float` and `Float32` as FloatLib models of
binary64 and binary32 values and adds C's `round`, `floor` and `ceil`, so one definition of each
host operation serves both types. The word operations `Word.ofNatBits`, `Word.succ` and `Word.pred`
and the sign operations `HostFloat.signBit` and `HostFloat.copysign` are class fields that default
to their `BitVec` and FloatLib definitions. The `Float` and `Float32` instances compute them with
native integer operations and prove them equal to the defaults.

A quotient rule such as `seed / (2 * root)` first runs in floating point through checked operations,
which record range loss until the complete quotient has been evaluated. If a flag is raised, the
cold path evaluates the original finite coefficient trees over `Rat` and rounds each coefficient
once to the requested format. The same algebra carries the partial interval enclosures of compound
expressions, so its product and quotient rules are written once. Replay cannot recover information
lost before the quotient's inputs were formed.

`Float` and `Float32` take their `NatCast` from this module and their `RatCast` from
`HostFloat.ofRat`.

## Main definitions

- `Word` is the interchange word of a binary scalar type.
- `HostFloat` is a host binary type with its interchange format and C's rounding functions.
- `Coefficients α n` holds coefficients in `n` commuting square-zero variables;
  `CoefficientTree.mulDivTop k` is the mixed derivative of `a b / c` along `k` directions from
  them.
- `QuotientArithmetic` is the checked arithmetic of one complete quotient, with flags for
  range loss and the coefficient conversions of its cold path. It has instances for `Float`,
  `Float32` and the configured IEEE formats (`QuotientArithmetic.configured`).
- `Exact` is an exact value as a coefficient tree with `Rat` leaves, in which a computation that
  lost range is evaluated again (`QuotientArithmetic.recover`).
- `QuotientArithmetic.rational` evaluates a rational expression in checked arithmetic
  (`Flagged`) and, where a step loses range, rounds its exact value (`Exact`) once.
- `HostFloat.ofRat` rounds a rational once to a host format, when `NatCast`, `Neg` and
  `Div` are the format's IEEE 754 conversion, negation and division.

## Main statements

- `Numeric.bits_copySign`: in a format with signed zeros, the word of
  `Model.copySign a b` is the word of `a` with the sign bit of `b`.
-/

@[expose] public section

namespace TorchLean.Numeric

/-- The interchange word of a binary scalar type (IEEE 754-2019 3.4): one word of `width` bits per
value, from which the value is recovered. `ofNatBits`, `succ` and `pred` default to their `BitVec`
formulas, and an instance that computes them otherwise proves its version equal. -/
class Word (α : Type) where
  /-- The width of a word. -/
  width : Nat
  /-- The word of a value. -/
  toBits : α → BitVec width
  /-- The value of a word. -/
  ofBits : BitVec width → α
  /-- A value is the value of its word. -/
  ofBits_toBits : ∀ x, ofBits (toBits x) = x
  /-- The value of the word of the natural number `n`, taken modulo `2 ^ width`. -/
  ofNatBits (n : Nat) : α := ofBits (BitVec.ofNat width n)
  /-- `ofNatBits n` is `ofBits (BitVec.ofNat width n)`. -/
  ofNatBits_eq : ∀ n, ofNatBits n = ofBits (BitVec.ofNat width n) := by intros; rfl
  /-- The value of the next word: the word of `x` plus one, modulo `2 ^ width`. -/
  succ (x : α) : α := ofBits (toBits x + 1)
  /-- `succ x` is `ofBits (toBits x + 1)`. -/
  succ_eq : ∀ x, succ x = ofBits (toBits x + 1) := by intros; rfl
  /-- The value of the previous word: the word of `x` minus one, modulo `2 ^ width`. -/
  pred (x : α) : α := ofBits (toBits x - 1)
  /-- `pred x` is `ofBits (toBits x - 1)`. -/
  pred_eq : ∀ x, pred x = ofBits (toBits x - 1) := by intros; rfl

/-- The word of a `Float` is its binary64 encoding, with `ofNatBits`, `succ` and `pred` in `UInt64`
arithmetic. -/
@[inline] instance : Word Float where
  width := 64
  toBits x := x.toBits.toBitVec
  ofBits b := Float.ofBits ⟨b⟩
  ofBits_toBits := FloatLib.Floats.ExecFloat.Binary.toFloat_ofFloat
  ofNatBits n := Float.ofBits n.toUInt64
  ofNatBits_eq _ := rfl
  succ x := Float.ofBits (x.toBits + 1)
  succ_eq _ := rfl
  pred x := Float.ofBits (x.toBits - 1)
  pred_eq _ := rfl

/-- The word of a `Float32` is its binary32 encoding, with `ofNatBits`, `succ` and `pred` in
`UInt32` arithmetic. -/
@[inline] instance : Word Float32 where
  width := 32
  toBits x := x.toBits.toBitVec
  ofBits b := Float32.ofBits ⟨b⟩
  ofBits_toBits := FloatLib.Floats.ExecFloat.Binary.toFloat32_ofFloat32
  ofNatBits n := Float32.ofBits n.toUInt32
  ofNatBits_eq _ := rfl
  succ x := Float32.ofBits (x.toBits + 1)
  succ_eq _ := rfl
  pred x := Float32.ofBits (x.toBits - 1)
  pred_eq _ := rfl

section ConfiguredWord

open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats (ExecFloat)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

/-- The word of a configured FloatLib value is its complete encoding of `format.bitWidth` bits. -/
instance Word.configured : Word (ExecFloat (Configured.Family format code plan)) where
  width := format.bitWidth
  toBits x := (ExecFloat.Binary.toModel x).bits
  ofBits b := ExecFloat.Binary.ofModel ⟨b⟩
  ofBits_toBits := ExecFloat.Binary.ofModel_toModel

end ConfiguredWord

section

open FloatLib.Floats.Formats.BinaryInterchange

/-- In a format with signed zeros, the word of `Model.copySign a b` is the word of `a` with the
sign bit of `b`. -/
theorem bits_copySign {fmt : FloatFormat}
    (h : fmt.supportsSignedZero = true) (a b : Model fmt) :
    (Model.copySign a b).bits = (a.bits &&& ~~~BitVec.twoPow _ (fmt.bitWidth - 1)) |||
      (b.bits &&& BitVec.twoPow _ (fmt.bitWidth - 1)) := by
  ext i hi
  by_cases hsign : i = fmt.bitWidth - 1
  · subst hsign
    simpa [Model.signBit_eq_msb, BitVec.msb_eq_getLsbD_last, BitVec.getLsbD_eq_getElem hi] using
      Model.signBit_copySign_of_supportsSignedZero a b h
  · have : i < fmt.fracWidth + fmt.expWidth := by unfold FloatFormat.bitWidth at hi hsign; omega
    have field {x y : Model fmt} (hexp : x.expField = y.expField)
        (hfrac : x.fracField = y.fracField) : x.bits[i] = y.bits[i] := by
      by_cases hlow : i < fmt.fracWidth
      · simpa [Model.fracField, FloatFormat.fracMask, FloatFormat.ofWordNat,
          FloatFormat.fracMaskNat, BitVec.getElem_eq_testBit_toNat, hlow, hi] using
          congrArg (·.testBit i) hfrac
      · simpa [Model.expField, FloatFormat.expAllOnes, FloatFormat.ofWordNat,
          FloatFormat.expAllOnesNat, BitVec.getElem_eq_testBit_toNat,
          Nat.add_sub_of_le (Nat.not_lt.1 hlow), show i - fmt.fracWidth < fmt.expWidth by omega,
          show i - fmt.fracWidth < fmt.bitWidth by omega] using
          congrArg (·.testBit (i - fmt.fracWidth)) hexp
    simpa [hsign] using field (Model.expField_copySign a b) (Model.fracField_copySign a b)

/-- A host binary floating-point type: `Word` encodings of the interchange format `format`, with
C's `round`, `floor` and `ceil`. `signBit` and `copysign` default to FloatLib's `Model.signBit` and
`Model.copySign`, and an instance that computes them otherwise proves its version equal. -/
class HostFloat (α : Type) extends Word α where
  /-- The interchange format of the words. -/
  format : FloatLib.Floats.Formats.BinaryInterchange.FloatFormat
  /-- A word has the width of the format. -/
  width_eq : width = format.bitWidth
  /-- C's `round`: the nearest integral value, a tie away from zero. -/
  roundAway : α → α
  /-- C's `floor`: the largest integral value not above the argument. -/
  floor : α → α
  /-- C's `ceil`: the smallest integral value not below the argument. -/
  ceil : α → α
  /-- The sign bit of `x`. -/
  signBit (x : α) : Bool := (⟨(toBits x).cast width_eq⟩ : Model format).signBit
  /-- `signBit x` is the sign bit of the FloatLib model of `x`. -/
  signBit_eq : ∀ x, signBit x = (⟨(toBits x).cast width_eq⟩ : Model format).signBit := by
    intros; rfl
  /-- C's `copysign`: the magnitude of `x` with the sign bit of `y`. A NaN result is Lean's
  canonical NaN, `0x7FF8000000000000` in `Float` and `0x7FC00000` in `Float32`, whatever the sign
  of `y`. Lean 4.37.0's bit conversions in `object.cpp` (`lean_float_of_bits` and the rest) map
  every NaN to that quiet NaN, and so drop the sign that C23's `copysign` takes from `y`
  (7.12.11.1 of the draft WG14 N3096). -/
  copysign (x y : α) : α := ofBits ((Model.copySign (⟨(toBits x).cast width_eq⟩ : Model format)
    ⟨(toBits y).cast width_eq⟩).bits.cast width_eq.symm)
  /-- `copysign x y` is FloatLib's `Model.copySign` of the models of `x` and `y`. -/
  copysign_eq : ∀ x y, copysign x y = ofBits ((Model.copySign
    (⟨(toBits x).cast width_eq⟩ : Model format) ⟨(toBits y).cast width_eq⟩).bits.cast
      width_eq.symm) := by intros; rfl

/-- `Float` is binary64, with the C library's `round`, `floor` and `ceil`, and `signBit` and
`copysign` by masks of the `UInt64` word. -/
@[inline] instance : HostFloat Float where
  toWord := inferInstance
  format := .binary64
  width_eq := rfl
  roundAway := Float.round
  floor := Float.floor
  ceil := Float.ceil
  signBit x := x.toBits &&& 0x8000000000000000 != 0
  signBit_eq _ := rfl
  copysign x y :=
    Float.ofBits ((x.toBits &&& 0x7FFFFFFFFFFFFFFF) ||| (y.toBits &&& 0x8000000000000000))
  copysign_eq _ _ := by rw [bits_copySign rfl]; rfl

/-- `Float32` is binary32, with the C library's `roundf`, `floorf` and `ceilf`, and `signBit` and
`copysign` by masks of the `UInt32` word. -/
@[inline] instance : HostFloat Float32 where
  toWord := inferInstance
  format := .binary32
  width_eq := rfl
  roundAway := Float32.round
  floor := Float32.floor
  ceil := Float32.ceil
  signBit x := x.toBits &&& 0x80000000 != 0
  signBit_eq _ := rfl
  copysign x y := Float32.ofBits ((x.toBits &&& 0x7FFFFFFF) ||| (y.toBits &&& 0x80000000))
  copysign_eq _ _ := by rw [bits_copySign rfl]; rfl

end

namespace HostFloat

open FloatLib.Floats.Formats.BinaryInterchange

variable {α : Type} [HostFloat α]

/-- The FloatLib model of a host value: its word read in the format `HostFloat.format α`. -/
@[inline] def toModel (x : α) : Model (HostFloat.format α) :=
  ⟨(Word.toBits x).cast (HostFloat.width_eq (α := α))⟩

/-- The host value of a FloatLib model word. -/
@[inline] def ofModel (m : Model (HostFloat.format α)) : α :=
  Word.ofBits (m.bits.cast (HostFloat.width_eq (α := α)).symm)

/-- `+∞` in the host format. -/
@[inline] def posInf : α := ofModel (Model.posInf _)

/-- `-∞` in the host format. -/
@[inline] def negInf : α := ofModel (Model.negInf _)

end HostFloat

/-- Coefficients in `n` commuting square-zero variables, with a chosen scalar carrier. -/
inductive Coefficients (α : Type) : Nat → Type where
  /-- A tree in no variables, one scalar. -/
  | scalar : α → Coefficients α 0
  /-- `dual x dx` is `x + dx ε` for one more square-zero variable `ε`. -/
  | dual {n : Nat} :
      Coefficients α n → Coefficients α n → Coefficients α (n + 1)
  deriving BEq, ReflBEq, LawfulBEq

/-- Coefficient trees with `Rat` leaves by default, as exact replay uses them. Enclosure replay
chooses another leaf carrier. -/
abbrev CoefficientTree (n : Nat) (α : Type := Rat) := Coefficients α n

namespace CoefficientTree

/-- Constant coefficient, obtained by setting all square-zero variables to zero. -/
def primal {α : Type} : {n : Nat} → CoefficientTree n α → α
  | _, .scalar x => x
  | _, .dual x _ => primal x

/-- Add corresponding coefficients using the chosen leaf arithmetic. -/
def add {α : Type} [Add α] : {n : Nat} → CoefficientTree n α →
    CoefficientTree n α → CoefficientTree n α
  | _, .scalar x, .scalar y => .scalar (x + y)
  | _, .dual x dx, .dual y dy => .dual (add x y) (add dx dy)

/-- Subtract corresponding coefficients using the chosen leaf arithmetic. -/
def sub {α : Type} [Sub α] : {n : Nat} → CoefficientTree n α →
    CoefficientTree n α → CoefficientTree n α
  | _, .scalar x, .scalar y => .scalar (x - y)
  | _, .dual x dx, .dual y dy => .dual (sub x y) (sub dx dy)

/-- Multiply coefficient trees using the product rule at each square-zero extension. -/
def mul {α : Type} [Add α] [Mul α] : {n : Nat} → CoefficientTree n α →
    CoefficientTree n α → CoefficientTree n α
  | _, .scalar x, .scalar y => .scalar (x * y)
  | _, .dual x dx, .dual y dy => .dual (mul x y) (add (mul dx y) (mul x dy))

/-- Divide coefficient trees by the quotient rule. Rational callers check the primal denominator
first, and partial enclosure arithmetic propagates a failed or zero-crossing divisor at each leaf.
-/
def div {α : Type} [Add α] [Sub α] [Mul α] [Div α] : {n : Nat} →
    CoefficientTree n α → CoefficientTree n α → CoefficientTree n α
  | _, .scalar x, .scalar y => .scalar (x / y)
  | _, .dual x dx, .dual y dy =>
      let q := div x y
      .dual q (div (sub dx (mul q dy)) y)

/-- Change the leaf representation without changing the differentiation directions. -/
def map {α β : Type} (f : α → β) : {n : Nat} →
    CoefficientTree n α → CoefficientTree n β
  | _, .scalar x => .scalar (f x)
  | _, .dual x dx => .dual (map f x) (map f dx)

/-- Convert every coefficient, propagating a failed conversion. -/
def mapM {α β : Type} {m : Type → Type} [Monad m] (f : α → m β) : {n : Nat} →
    CoefficientTree n α → m (CoefficientTree n β)
  | _, .scalar x => return .scalar (← f x)
  | _, .dual x dx => return .dual (← mapM f x) (← mapM f dx)

/-- A constant has zero coefficients in every differentiation direction. -/
def ofScalar {α : Type} [Zero α] : (n : Nat) → α → CoefficientTree n α
  | 0, x => .scalar x
  | n + 1, x => .dual (ofScalar n x) (ofScalar n 0)

/-- Lift a scalar exponential through the coefficient product rule, with derivative
`exp x * dx`. -/
def exp {α : Type} [Add α] [Mul α] (evaluate : α → α) : {n : Nat} →
    CoefficientTree n α → CoefficientTree n α
  | _, .scalar x => .scalar (evaluate x)
  | _, .dual x dx =>
      let value := exp evaluate x
      .dual value (mul value dx)

/-- The least depth `k` at which the tree is nonzero once every variable after the `k`-th is set
to zero, or `none` for the zero tree. -/
def nonzeroDepth? {α : Type} [Zero α] [BEq α] : {n : Nat} → CoefficientTree n α → Option Nat
  | _, .scalar x => if x == 0 then none else some 0
  | n + 1, .dual x dx => (nonzeroDepth? x).or ((nonzeroDepth? dx).map fun _ => n + 1)

/-- The primal coefficient of a sum. -/
theorem primal_add {α : Type} [Add α] {n : Nat} (left right : CoefficientTree n α) :
    primal (add left right) = primal left + primal right := by
  induction n with
  | zero => cases left; cases right; rfl
  | succ n ih =>
      cases left with | dual left leftDirection =>
        cases right with | dual right rightDirection => exact ih left right

/-- The primal coefficient of a difference. -/
theorem primal_sub {α : Type} [Sub α] {n : Nat} (left right : CoefficientTree n α) :
    primal (sub left right) = primal left - primal right := by
  induction n with
  | zero => cases left; cases right; rfl
  | succ n ih =>
      cases left with | dual left leftDirection =>
        cases right with | dual right rightDirection => exact ih left right

/-- The primal coefficient of a product. -/
theorem primal_mul {α : Type} [Add α] [Mul α] {n : Nat}
    (left right : CoefficientTree n α) :
    primal (mul left right) = primal left * primal right := by
  induction n with
  | zero => cases left; cases right; rfl
  | succ n ih =>
      cases left with | dual left leftDirection =>
        cases right with | dual right rightDirection => exact ih left right

/-- The primal coefficient of a quotient. -/
theorem primal_div {α : Type} [Add α] [Sub α] [Mul α] [Div α] {n : Nat}
    (left right : CoefficientTree n α) :
    primal (div left right) = primal left / primal right := by
  induction n with
  | zero => cases left; cases right; rfl
  | succ n ih =>
      cases left with | dual left leftDirection =>
        cases right with | dual right rightDirection => exact ih left right

/-- Mapping the leaf values commutes with taking the primal coefficient. -/
theorem primal_map {α β : Type} (function : α → β) {n : Nat}
    (coefficients : CoefficientTree n α) :
    primal (map function coefficients) = function (primal coefficients) := by
  induction n with
  | zero => cases coefficients; rfl
  | succ n ih =>
      cases coefficients with | dual coefficients direction => exact ih coefficients

/-- The tree in `n` variables whose coefficient at the monomial of the variables of the set bits of
`j` is `f j`, bit `i` for variable `i + 1`: the last variable is the high bit. -/
def ofFn {α : Type} : (n : Nat) → (Fin (2 ^ n) → α) → CoefficientTree n α
  | 0, f => .scalar (f 0)
  | n + 1, f =>
      .dual (ofFn n fun j => f ⟨j, by have := j.isLt; rw [Nat.pow_succ]; omega⟩)
        (ofFn n fun j => f ⟨2 ^ n + j, by have := j.isLt; rw [Nat.pow_succ]; omega⟩)

/-- The coefficient of the product of all the variables. -/
def top {α : Type} : {n : Nat} → CoefficientTree n α → α
  | _, .scalar x => x
  | _, .dual _ dx => top dx

/-- The coefficient of the product of all `k` variables in `a b / c`, where entry `3 j + v` of `x`
is the coefficient at monomial `j` (`ofFn`) of `a`, `b` and `c` for `v = 0, 1, 2`: the mixed
derivative of `a b / c` along `k` directions. At `k = 0` the inputs are `a, b, c` and the value
is `a b / c`; the inputs at `k + 1` are those at `k` followed by their tangents along the new
direction, so `x` at `k = 1` is `a, b, c, da, db, dc`. -/
def mulDivTop {β : Type} [Add β] [Sub β] [Mul β] [Div β] (k : Nat) (x : Fin (3 * 2 ^ k) → β) :
    β :=
  let tree (v : Nat) (hv : v < 3) : CoefficientTree k β :=
    ofFn k fun j => x ⟨3 * j + v, by have := j.isLt; omega⟩
  top (div (mul (tree 0 (by decide)) (tree 1 (by decide))) (tree 2 (by decide)))

end CoefficientTree

/-- An exact value as a coefficient tree with `Rat` leaves. `defined` is `false` once a divisor's
primal is zero, and `tree` is then not the value. -/
structure Exact (n : Nat) where
  /-- The tree. -/
  tree : CoefficientTree n
  /-- Whether every divisor has a nonzero primal. -/
  defined : Bool

instance {n : Nat} : Add (Exact n) :=
  ⟨fun x y => ⟨CoefficientTree.add x.tree y.tree, x.defined && y.defined⟩⟩

instance {n : Nat} : Sub (Exact n) :=
  ⟨fun x y => ⟨CoefficientTree.sub x.tree y.tree, x.defined && y.defined⟩⟩

instance {n : Nat} : Mul (Exact n) :=
  ⟨fun x y => ⟨CoefficientTree.mul x.tree y.tree, x.defined && y.defined⟩⟩

instance {n : Nat} : Div (Exact n) :=
  ⟨fun x y => ⟨CoefficientTree.div x.tree y.tree, x.defined && y.defined && y.tree.primal != 0⟩⟩

/-- The rational constant `q`, with zero coefficients in every differentiation direction. -/
def Exact.ofRat {n : Nat} (q : Rat) : Exact n := ⟨CoefficientTree.ofScalar n q, true⟩

/--
Checked arithmetic for one complete quotient, together with conversion to and from finite
coefficient trees.

Each operation returns its value and range flags, a natural number read as bits, that record a
nonfinite or subnormal result, including a nonzero product or quotient rounded to zero. Zero means
no range loss. The flags of a carrier of depth `d` use bits `0` to `d`: scalar carriers set bit
`0`, and `Dual α` keeps the flags of its primal arithmetic at `α` and sets bit `d`, its own depth,
where the arithmetic of its tangent loses range. Unsupported carriers use the ordinary operations
and supply no conversion. A computation that repairs its value other than through `recover` passes
`merge` the conditions that triggered the repair as flags of the same kind, with bit `k` set where
the computation at depth `k` meets the condition.
-/
class QuotientArithmetic (α : Type) where
  /-- Whether the carrier supplies checked operations and a conversion. -/
  supported : Bool := false
  /-- The depth of the coefficient trees that `encode` and `decode` convert. -/
  depth : Nat := 0
  /-- Addition with its range flags. -/
  addWithFlags : α → α → α × Nat
  /-- Subtraction with its range flags. -/
  subWithFlags : α → α → α × Nat
  /-- Multiplication with its range flags. -/
  mulWithFlags : α → α → α × Nat
  /-- Division with its range flags. -/
  divWithFlags : α → α → α × Nat
  /-- The finite coefficient tree of a value, if it has one. -/
  encode : α → Option (CoefficientTree depth) := fun _ => none
  /-- The value of a finite coefficient tree, if it has one. -/
  decode : CoefficientTree depth → Option α := fun _ => none
  /-- Copy the scalar primal's native sign of zero after replaying derivative coefficients. -/
  copyPrimal : α → α → α := fun _ y => y
  /-- `merge flags ordinary repaired` is the value of a computation whose ordinary value `ordinary`
  met the conditions `flags` and was repaired to `repaired`: `repaired` at scalar carriers, and at
  `Dual α` the tangent of `repaired` with the primal of `ordinary` where the flags at the depths of
  `α` (bits `0` to its depth) are zero, and their `merge` at `α` otherwise. A condition that only
  the tangent arithmetic meets leaves the primal of `ordinary`. -/
  merge : Nat → α → α → α := fun _ _ repaired => repaired
  /-- `recover flags inputs exact ordinary` is the value of a computation of `exact` at `inputs`
  whose ordinary value `ordinary` raised the range flags `flags`: `ordinary` where `flags` is zero,
  and otherwise the value of `exact` over the coefficient trees of the inputs (`Exact`) rounded
  once. It is `ordinary` where an input has no finite tree, a divisor is exactly zero or the value
  does not decode, and where the exact value and `ordinary` are zero `copyPrimal` gives it the sign
  of `ordinary`. `Dual α` recovers its primal at `α`, from the primals and the flags of its primal
  arithmetic, so its primal is the same computation's at `α` and a flag that only the tangent
  arithmetic raises leaves it unchanged. -/
  recover : {n : Nat} → Nat → (Fin n → α) → ({d : Nat} → (Fin n → Exact d) → Exact d) → α →
      α :=
    fun flags inputs exact ordinary =>
      if flags == 0 then ordinary
      -- Encoding every input first leaves `exact` plain tree arithmetic, which the roundoff
      -- analysis reads.
      else if h : ∀ i, (encode (inputs i)).isSome then
        let value := exact fun i => (⟨(encode (inputs i)).get (h i), true⟩ : Exact depth)
        if !value.defined then ordinary
        else
          match decode value.tree with
          | none => ordinary
          | some recovered =>
              -- Rational zero has no sign, so a zero ordinary value supplies it.
              if value.tree.primal == 0 && (encode ordinary).any (·.primal == 0) then
                copyPrimal ordinary recovered
              else recovered
      else ordinary

/-- The ordinary operations with no flags and no conversion, for unsupported carriers. -/
instance (priority := low) QuotientArithmetic.unsupported {α : Type} [Add α] [Sub α] [Mul α]
    [Div α] : QuotientArithmetic α where
  addWithFlags x y := (x + y, 0)
  subWithFlags x y := (x - y, 0)
  mulWithFlags x y := (x * y, 0)
  divWithFlags x y := (x / y, 0)

/-- A value with the range flags of the checked operations that formed it, combined by bitwise
OR. Its arithmetic is `QuotientArithmetic`'s checked arithmetic. -/
structure Flagged (α : Type) where
  /-- The value. -/
  value : α
  /-- The flags of every operation that formed it. -/
  flags : Nat := 0

instance {α : Type} [ops : QuotientArithmetic α] : Add (Flagged α) where
  add x y := let (v, f) := ops.addWithFlags x.value y.value; ⟨v, x.flags ||| y.flags ||| f⟩

instance {α : Type} [ops : QuotientArithmetic α] : Sub (Flagged α) where
  sub x y := let (v, f) := ops.subWithFlags x.value y.value; ⟨v, x.flags ||| y.flags ||| f⟩

instance {α : Type} [ops : QuotientArithmetic α] : Mul (Flagged α) where
  mul x y := let (v, f) := ops.mulWithFlags x.value y.value; ⟨v, x.flags ||| y.flags ||| f⟩

instance {α : Type} [ops : QuotientArithmetic α] : Div (Flagged α) where
  div x y := let (v, f) := ops.divWithFlags x.value y.value; ⟨v, x.flags ||| y.flags ||| f⟩

/-- The rational expression `f` at the inputs `x`, in checked arithmetic (`Flagged`). Where a step
raises a range flag, `f` is evaluated exactly over the finite coefficient trees of the inputs
(`Exact`) and its value is rounded once; where an input has no finite tree, a divisor is exactly
zero or the exact value does not decode, the checked value is kept. The recovery is
`QuotientArithmetic.recover`, so at `Dual α` the primal is `rational f` at the primals and only the
tangent comes from the exact value: a flag that only the tangent arithmetic raises, as the square
of a divisor that overflows, leaves the primal of the ordinary computation. A carrier without
checked arithmetic returns `ordinary ()`, which the caller defines as `f` in some other form. -/
def QuotientArithmetic.rational {α : Type} [ops : QuotientArithmetic α] {n : Nat}
    (f : {β : Type} → [Add β] → [Sub β] → [Mul β] → [Div β] → (Fin n → β) → β)
    (x : Fin n → α) (ordinary : Unit → α) : α :=
  if !ops.supported then ordinary ()
  else
    let checked := f fun i => (⟨x i, 0⟩ : Flagged α)
    if checked.flags == 0 then checked.value
    else ops.recover checked.flags x (fun inputs => f inputs) checked.value

/-- Native constants, selected by the scalar type. -/
class NativeFormat (α : Type) where
  /-- The native zero. -/
  zero : α
  /-- The smallest positive normal value. -/
  minNormal : α
  /-- The negation of `minNormal`. -/
  negMinNormal : α

-- Initialize the native constants once, outside all checked operations.
/-- The binary64 constants, from their bits. -/
@[noinline] instance : NativeFormat Float where
  zero := Word.ofBits 0
  minNormal := Word.ofBits 0x0010000000000000
  negMinNormal := Word.ofBits 0x8010000000000000

/-- The binary32 constants, from their bits. -/
@[noinline] instance : NativeFormat Float32 where
  zero := Word.ofBits 0
  minNormal := Word.ofBits 0x00800000
  negMinNormal := Word.ofBits 0x80800000

/-- The rational `value` rounded once to the host format, to nearest with ties to even, when
`NatCast`, `Neg` and `Div` are the format's IEEE 754 conversion, negation and division. -/
def HostFloat.ofRat {α : Type} [HostFloat α] [NatCast α] [Neg α] [Div α]
    (value : Rat) : α :=
  -- A numerator and denominator of magnitude at most `2^p`, for the precision `p`, are exact, so
  -- their native quotient rounds the value once. Larger ones could round twice or overflow to
  -- `∞ / ∞`, so FloatLib rounds the exact rational instead.
  let bound := 2 ^ ((HostFloat.format α).fracWidth + 1)
  if value.num.natAbs ≤ bound && value.den ≤ bound then
    let quotient := (value.num.natAbs : α) / (value.den : α)
    if value.num < 0 then -quotient else quotient
  else
    HostFloat.ofModel
      (FloatLib.Floats.Formats.BinaryInterchange.Model.ofRat (HostFloat.format α) value)

namespace NativeFormat

variable {α : Type} [NativeFormat α] [BEq α] [LT α] [DecidableLT α] [Sub α]

/-- One when `x == NativeFormat.zero`, and zero otherwise. -/
@[inline] def zeroFlag (x : α) : Nat := (x == NativeFormat.zero).toNat

-- `x - x` is zero for finite `x` and NaN otherwise, and comparing that difference with itself
-- detects NaN without a floating zero constant.
/-- One when `x` is not finite, and zero otherwise. -/
@[inline] def nonfiniteFlag (x : α) : Nat :=
  let difference := x - x
  (difference == difference).toNat ^^^ 1

-- Only predicates cross this boundary, and value-producing arithmetic stays inline.
-- The open interval (-minNormal, minNormal) holds only finite values, and excluding zero from it
-- leaves the subnormals, so its branch needs a zero check. Outside it, only nonfiniteness can
-- raise a flag.
/-- The range flags of a native sum or difference `z`: one when `z` is subnormal (nonzero by
`zero` and strictly between `negMinNormal` and `minNormal`) or not finite, and zero otherwise. -/
@[noinline, specialize] def addSubFlags (zero : α → Nat) (z : α) : Nat :=
  if ((decide (NativeFormat.negMinNormal < z)).toNat &&&
      (decide (z < NativeFormat.minNormal)).toNat) == 1 then
    zero z ^^^ 1
  else nonfiniteFlag z

/-- Range flags for the native product `z = x * y`, with native zero equality. Inside the open
subnormal interval, which includes zero, the flag is raised when both inputs are nonzero, so a
product rounded to zero is caught. `z` must be the actual product of `x` and `y`. -/
@[noinline, specialize] def productFlags (zero : α → Nat) (x y z : α) : Nat :=
  if ((decide (NativeFormat.negMinNormal < z)).toNat &&&
      (decide (z < NativeFormat.minNormal)).toNat) == 1 then
    (zero x ^^^ 1) &&& (zero y ^^^ 1)
  else nonfiniteFlag z

/-- Range flags for the actual native quotient `z = x / y`, using native zero equality.
A zero denominator already makes the result nonfinite. A zero or subnormal result with a
nonzero numerator requires replay. This formula assumes `z` is the actual division result. -/
@[noinline, specialize] def quotientFlags (zero : α → Nat) (x z : α) : Nat :=
  if ((decide (NativeFormat.negMinNormal < z)).toNat &&&
      (decide (z < NativeFormat.minNormal)).toNat) == 1 then
    zero x ^^^ 1
  else nonfiniteFlag z

/-- The native sum `x + y` with its range flags. -/
@[inline] def addWithFlags [Add α] (x y : α) : α × Nat :=
  let z := x + y
  (z, addSubFlags zeroFlag z)

/-- The native difference `x - y` with its range flags. -/
@[inline] def subWithFlags (x y : α) : α × Nat :=
  let z := x - y
  (z, addSubFlags zeroFlag z)

/-- The native product `x * y` with its `productFlags`. -/
@[inline] def mulWithFlags [Mul α] (x y : α) : α × Nat :=
  let z := x * y
  (z, productFlags zeroFlag x y z)

/-- The native quotient `x / y` with its `quotientFlags`. -/
@[inline] def divWithFlags [Div α] (x y : α) : α × Nat :=
  let z := x / y
  (z, quotientFlags zeroFlag x z)

/-- A checked product whose value is its operand `x`, by a factor `y` that is not the native zero,
such as `x * 1` in a binary format, has `x`'s own range flags (`addSubFlags`: `x` subnormal or not
finite), so its range check needs no product: a backend that knows a factor is one tests the
operand alone and makes the same decision. -/
theorem mulWithFlags_of_mul_eq [Mul α] {x y : α} (hxy : x * y = x) (hy : zeroFlag y = 0) :
    mulWithFlags x y = (x, addSubFlags zeroFlag x) := by
  have hbit : (zeroFlag x ^^^ 1) &&& (0 ^^^ 1) = zeroFlag x ^^^ 1 := by
    unfold zeroFlag
    cases x == NativeFormat.zero <;> rfl
  simp only [mulWithFlags, productFlags, addSubFlags, hxy, hy, hbit]

/-- The premises of `mulWithFlags_of_mul_eq` hold in binary64 at the operand `0.5` and the factor
one, both decided on the words: `0.5 * 1` has the word of `0.5`, and one is not the native zero. -/
theorem mulWithFlags_half_one :
    mulWithFlags (0.5 : Float) 1 = (0.5, addSubFlags zeroFlag (0.5 : Float)) :=
  mulWithFlags_of_mul_eq
    (by
      have h : Word.toBits ((0.5 : Float) * 1) = Word.toBits (0.5 : Float) := by decide
      rw [← Word.ofBits_toBits ((0.5 : Float) * 1), h, Word.ofBits_toBits])
    (by decide)

end NativeFormat

/-- Checked native arithmetic, encoding a finite value as its exact rational. -/
@[inline] instance QuotientArithmetic.native {α : Type} [NativeFormat α] [HostFloat α] [BEq α]
    [LT α] [DecidableLT α] [Add α] [Sub α] [Mul α] [Div α] [NatCast α] [Neg α] :
    QuotientArithmetic α where
  supported := true
  addWithFlags x y := NativeFormat.addWithFlags x y
  subWithFlags x y := NativeFormat.subWithFlags x y
  mulWithFlags x y := NativeFormat.mulWithFlags x y
  divWithFlags x y := NativeFormat.divWithFlags x y
  encode x := (FloatLib.Floats.Formats.BinaryInterchange.Model.toRat?
    (HostFloat.toModel x)).map Coefficients.scalar
  decode | .scalar x => some (HostFloat.ofRat x)
  copyPrimal x _ := x

section Configured

open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats (ExecFloat)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/--
The range flags of a configured result `value`: one when `value` is not finite or is subnormal,
and zero otherwise. These are the conditions the native flags test, so a configured and a native
computation in the same binary format raise flags at the same results.

IEEE status is not read. An invalid operation, a division by zero and an overflow give a value that
is not finite. An exact subnormal result raises no underflow but is flagged, because later products
and quotients can lose its coefficients. A result rounded up to the least normal magnitude raises
underflow but is normal, with an error of at most half a unit in its last place, and is not
flagged. In binary32, `2^-70 * 2^-70` is the exact subnormal `2^-140`: IEEE raises no flag there,
and this flag is set.
-/
def QuotientArithmetic.configuredFlags (value : Value) : Nat :=
  (!ExecFloat.Binary.isFinite value || ExecFloat.Binary.isSubnormal value).toNat

/--
Configured values with IEEE exceptional encoding use FloatLib's nearest-even operations and
exact finite decoder, including custom exponent biases.
Each operation rounds on the descriptor model and repacks the result through the codec,
independently of the selected arithmetic backend. A product also flags a result that is zero while
no factor is, and a quotient one that is zero while the dividend is not.

The complete derivative tree is replayed by the recursive `Dual` instance. Every coefficient is
rounded independently to the original descriptor and storage plan, including formats wider than
binary64. Finite-only encodings are not enabled: their saturation policy would require a separate
derivative contract. True coefficients outside the IEEE range may still round to zero or infinity.
-/
instance QuotientArithmetic.configured : QuotientArithmetic Value where
  supported := format.encoding == .ieee
  addWithFlags x y :=
    let z : Value := ExecFloat.Binary.ofModel <|
      Model.add (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
    (z, configuredFlags z)
  subWithFlags x y :=
    let z : Value := ExecFloat.Binary.ofModel <|
      Model.sub (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
    (z, configuredFlags z)
  mulWithFlags x y :=
    let z : Value := ExecFloat.Binary.ofModel <|
      Model.mul (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
    let lostZero := ExecFloat.Binary.isZero z && !ExecFloat.Binary.isZero x &&
      !ExecFloat.Binary.isZero y
    (z, configuredFlags z ||| lostZero.toNat)
  divWithFlags x y :=
    let z : Value := ExecFloat.Binary.ofModel <|
      Model.div (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
    let lostZero := ExecFloat.Binary.isZero z && !ExecFloat.Binary.isZero x
    (z, configuredFlags z ||| lostZero.toNat)
  encode x := (ExecFloat.Binary.toRat? x).map Coefficients.scalar
  decode
    | .scalar x => some <| ExecFloat.Binary.ofModel <| Model.ofRat format x
  copyPrimal x _ := x

end Configured

end TorchLean.Numeric

namespace TorchLean

/-- Round a natural once to binary64. -/
instance instNatCastFloat : NatCast Float where
  natCast := Float.ofNat

/-- Round a natural once to binary32. -/
instance instNatCastFloat32 : NatCast Float32 where
  natCast := Float32.ofNat

/-- Round a rational once to binary64. -/
instance instRatCastFloat : RatCast Float where
  ratCast value := Numeric.HostFloat.ofRat value

/-- Round a rational once to binary32, without an intermediate binary64 rounding. For
`1 + 2^-24 + 2^-60` that gives `1 + 2^-23`, where a binary64 step would stop at the tie
`1 + 2^-24`, which then rounds to even, `1`. -/
instance instRatCastFloat32 : RatCast Float32 where
  ratCast value := Numeric.HostFloat.ofRat value

section Unit

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

/-- The number of 32-bit draws, `2^32`, built once: as a literal, compiled code would form it for
every draw. -/
@[noinline] def Numeric.HostFloat.drawCount : Nat := 2 ^ 32

/-- The unit of a 32-bit draw `d` in binary64: `d` divided by `2^32` in binary64, which is the
fraction `d / 2^32` rounded once for every `d < 2^32` (`unitDraw_eq`). -/
@[inline] def Numeric.HostFloat.unitDraw (d : Nat) : Float :=
  Float.ofNat d / Float.ofNat Numeric.HostFloat.drawCount

/-- The binary64 quotient of two natural numbers in `(0, 2^53]` is their exact quotient rounded
once: both are binary64 numbers. -/
private theorem Numeric.HostFloat.toModel_ofFloat_ofNat_div_ofNat {a b : Nat}
    (ha : 0 < a) (ha' : a ≤ 2 ^ 53) (hb : 0 < b) (hb' : b ≤ 2 ^ 53) :
    ExecFloat.Binary.toModel
        (ExecFloat.Binary.ofFloat (Float.ofNat a / Float.ofNat b) : Binary64) =
      Model.ofRat .binary64 ((a : ℚ) / b) := by
  have hfmt : FloatFormat.binary64.isIEEE = true := by decide
  have hmax : (2 : ℝ) ^ 53 ≤ Model.toReal (Model.posMaxFinite .binary64) := by
    rw [Model.toReal_posMaxFinite_ieee _ hfmt]
    norm_num [FloatFormat.ieeeMaxNormalExponent, FloatLib.Floats.Formats.Flocq.bpow,
      Model.pow2_eq_two_pow, FloatLib.Numerics.binaryRadix, FloatLib.Numerics.Radix.toReal,
      show FloatFormat.binary64.fracWidth = 52 from rfl,
      show FloatFormat.binary64.bias = 1023 from rfl]
    have h2 : (2 : ℝ) ≤ 2 ^ 971 := le_self_pow₀ (by norm_num) (by norm_num)
    exact le_trans (by norm_num) (mul_le_mul_of_nonneg_left h2 (by norm_num))
  -- A natural number `n ≤ 2^53` converts to a finite model of value `n`.
  have hnat : ∀ n : Nat, n ≤ 2 ^ 53 →
      Model.isFinite (Model.ofRat .binary64 (n : ℚ)) = true ∧
        Model.toReal (Model.ofRat .binary64 (n : ℚ)) = n := by
    intro n hn
    have hfin := Model.isFinite_ofRat (format := .binary64) (n : ℚ) hfmt (by
      rw [Rat.cast_natCast, Nat.abs_cast]
      exact le_trans (by exact_mod_cast hn) hmax)
    refine ⟨hfin, ?_⟩
    rw [Model.toReal_ofRat_eq_roundAt _ hfmt hfin, Rat.cast_natCast]
    have := Model.roundAt_intCast_of_abs_le .binary64 (n := (n : ℤ)) (by
      rw [Int.cast_natCast, Nat.abs_cast]
      exact_mod_cast hn)
    simpa using this
  have hofNat : ∀ n : Nat,
      ExecFloat.Binary.toModel (ExecFloat.Binary.ofFloat (Float.ofNat n) : Binary64) =
        Model.ofRat .binary64 (n : ℚ) := by
    intro n
    rw [ExecFloat.Binary.toModel_ofFloat_ofNat]
    change _ = Model.roundRat FloatFormat.binary64 (decide ((n : ℚ).num < 0)) (n : ℚ).num.natAbs
      (n : ℚ).den
    simp [show ¬((n : ℤ) < 0) from not_lt.mpr (Int.natCast_nonneg n)]
  have hnative : ∀ n : Nat, n ≤ 2 ^ 53 → (Float.ofNat n).isFinite = true := by
    intro n hn
    rw [← ExecFloat.Binary.isFinite_ofFloat]
    change Model.isFinite
      (ExecFloat.Binary.toModel (ExecFloat.Binary.ofFloat (Float.ofNat n) : Binary64)) = true
    rw [hofNat]
    exact (hnat n hn).1
  obtain ⟨hxfin, hx⟩ := hnat a ha'
  obtain ⟨hyfin, hy⟩ := hnat b hb'
  have hy0 : Model.isZero (Model.ofRat .binary64 (b : ℚ)) = false := by
    cases h : Model.isZero (Model.ofRat .binary64 (b : ℚ)) with
    | false => rfl
    | true =>
        have := (Model.isZero_eq_true_iff_toReal_eq_zero _ hyfin).mp h
        rw [hy] at this
        exact absurd this (by positivity)
  have hquot : (0 : ℝ) < (a : ℝ) / b := by positivity
  have hbound : |(a : ℝ) / b| ≤ Model.toReal (Model.posMaxFinite .binary64) := by
    rw [abs_of_pos hquot]
    refine le_trans (div_le_self (by positivity) (by exact_mod_cast hb)) (le_trans ?_ hmax)
    exact_mod_cast ha'
  have hdivfin := Model.isFinite_div_of_abs_div_le_posMaxFinite _ _ hfmt hxfin hyfin hy0
    (by rwa [hx, hy])
  have hqfin := Model.isFinite_ofRat (format := .binary64) ((a : ℚ) / b) hfmt
    (by rwa [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast])
  rw [ExecFloat.Binary.toModel_ofFloat_div_of_isFinite _ _ (hnative a ha') (hnative b hb'),
    hofNat, hofNat]
  have hdiv := Model.toReal_div_eq_roundAt _ _ hfmt hyfin hdivfin
  rw [hx, hy] at hdiv
  have hq := Model.toReal_ofRat_eq_roundAt _ hfmt hqfin
  rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast] at hq
  have hpos : Model.underflowErrorAt .binary64 < (a : ℝ) / b := by
    rw [Model.underflowErrorAt_eq,
      show FloatFormat.binary64.minSubnormalExponent - 1 = -((1075 : ℕ) : ℤ) from rfl, zpow_neg,
      zpow_natCast]
    refine lt_of_lt_of_le (b := 1 / 2 ^ 53) ?_ ?_
    · rw [one_div]
      exact inv_strictAnti₀ (by positivity) (pow_lt_pow_right₀ one_lt_two (by norm_num))
    rw [div_le_div_iff₀ (by positivity) (by positivity), one_mul]
    exact le_trans (by exact_mod_cast hb')
      (le_mul_of_one_le_left (by positivity) (by exact_mod_cast ha))
  apply Model.eq_of_toReal_eq_of_nonzero
  · exact hdiv.trans hq.symm
  · intro h0
    exact (Model.roundAt_pos _ hpos).ne' (hdiv.symm.trans h0)

/-- The binary64 unit of a draw `d < 2^32` is the rational cast of the fraction `d / 2^32`, rounded
once: the cast divides the numerator and the denominator of the fraction in lowest terms, which
are at most `2^32`, and both quotients round the same fraction once. -/
theorem Numeric.HostFloat.unitDraw_eq {d : Nat} (hd : d < 2 ^ 32) :
    Numeric.HostFloat.unitDraw d = (Rat.cast ((d : ℚ) / ((2 ^ 32 : ℕ) : ℚ)) : Float) := by
  set q : ℚ := (d : ℚ) / ((2 ^ 32 : ℕ) : ℚ)
  have hqdiv : q = Rat.divInt d (2 ^ 32 : ℕ) := Rat.natCast_div_eq_divInt _ _
  have hden : q.den ≤ 2 ^ 32 := by
    have h := Rat.den_dvd (d : ℤ) ((2 ^ 32 : ℕ) : ℤ)
    rw [← hqdiv] at h
    exact_mod_cast Int.le_of_dvd (by positivity) h
  have hnum : q.num.natAbs ≤ d := by
    rcases Nat.eq_zero_or_pos d with h0 | hpos
    · subst h0
      simp [q]
    · have h := Rat.num_dvd (d : ℤ) (b := ((2 ^ 32 : ℕ) : ℤ)) (by positivity)
      rw [← hqdiv] at h
      exact Nat.le_of_dvd hpos (by simpa using Int.natAbs_dvd_natAbs.mpr h)
  have hnonneg : ¬ q.num < 0 := not_lt.mpr (Rat.num_nonneg.mpr (by positivity))
  have hbound : q.num.natAbs ≤ 2 ^ 53 ∧ q.den ≤ 2 ^ 53 :=
    ⟨le_trans hnum (le_trans hd.le (by norm_num)), le_trans hden (by norm_num)⟩
  -- The cast takes the fast path of `HostFloat.ofRat`.
  have hrhs : (Rat.cast q : Float) = Float.ofNat q.num.natAbs / Float.ofNat q.den := by
    change Numeric.HostFloat.ofRat q = _
    unfold Numeric.HostFloat.ofRat
    simp only [show (Numeric.HostFloat.format Float).fracWidth + 1 = 53 from rfl, hbound.1,
      hbound.2, decide_true, Bool.and_self, ↓reduceIte, hnonneg]
    rfl
  rw [hrhs]
  rcases Nat.eq_zero_or_pos d with h0 | hpos
  · subst h0
    have hq0 : q = 0 := by simp [q]
    rw [hq0]
    change Numeric.HostFloat.unitDraw 0 = Float.ofNat 0 / Float.ofNat 1
    have h : (Numeric.HostFloat.unitDraw 0).toBits = (Float.ofNat 0 / Float.ofNat 1).toBits := by
      decide
    calc Numeric.HostFloat.unitDraw 0
        = Numeric.Word.ofBits (Numeric.Word.toBits (Numeric.HostFloat.unitDraw 0)) :=
          (Numeric.Word.ofBits_toBits _).symm
      _ = Numeric.Word.ofBits (Numeric.Word.toBits (Float.ofNat 0 / Float.ofNat 1)) :=
          congrArg Numeric.Word.ofBits (congrArg UInt64.toBitVec h)
      _ = _ := Numeric.Word.ofBits_toBits _
  · have hnumpos : 0 < q.num.natAbs :=
      Int.natAbs_pos.mpr (Rat.num_ne_zero.mpr (by positivity))
    have hcast : ((q.num.natAbs : ℕ) : ℚ) = q.num := by
      rw [← Int.cast_natCast, Int.natAbs_of_nonneg (le_of_not_gt hnonneg)]
    have hval : ((q.num.natAbs : ℕ) : ℚ) / (q.den : ℚ) = q := by
      rw [hcast]
      exact Rat.num_div_den q
    have hl := Numeric.HostFloat.toModel_ofFloat_ofNat_div_ofNat hpos
      (le_trans hd.le (by norm_num)) (by positivity : 0 < 2 ^ 32) (by norm_num)
    have hr := Numeric.HostFloat.toModel_ofFloat_ofNat_div_ofNat hnumpos hbound.1
      q.den_pos hbound.2
    have heq :
        ExecFloat.Binary.toModel
            (ExecFloat.Binary.ofFloat (Numeric.HostFloat.unitDraw d) : Binary64) =
          ExecFloat.Binary.toModel (ExecFloat.Binary.ofFloat
            (Float.ofNat q.num.natAbs / Float.ofNat q.den) : Binary64) := by
      rw [hr, hval]
      exact hl
    calc Numeric.HostFloat.unitDraw d
        = ExecFloat.Binary.toFloat
            (ExecFloat.Binary.ofFloat (Numeric.HostFloat.unitDraw d) : Binary64) :=
          (ExecFloat.Binary.toFloat_ofFloat _).symm
      _ = ExecFloat.Binary.toFloat (ExecFloat.Binary.ofFloat
            (Float.ofNat q.num.natAbs / Float.ofNat q.den) : Binary64) :=
          by rw [Configured.Family.toModel_injective heq]
      _ = _ := ExecFloat.Binary.toFloat_ofFloat _

end Unit

end TorchLean
