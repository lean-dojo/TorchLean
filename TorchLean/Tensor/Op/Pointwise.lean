/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# Attributes and schedules of the pointwise operators

`DivRounding` and `GELUApproximation` are the static attributes that PyTorch passes `torch.div` and
`torch.nn.functional.gelu`, which `Op.div` and `Op.gelu` take. The pointwise operators of the op
table that the capture frontends recognize are the entries of `TorchLean.IR.Pointwise.entries`.

We wrote `remainderSchedule` and `divFloorSchedule` by hand from CPython 3.12's `float_rem` and
`_float_div_mod` (`Objects/floatobject.c`), following their steps. They depart from CPython at a
zero divisor, where Python raises and they return torch's IEEE results. `divFloorSchedule` also
departs at an infinite dividend over a finite divisor: it returns the infinite quotient, where
Python's `//` and torch both give a NaN. The scalar path of torch 2.8's CPU floor division,
`c10::div_floor_floating` (`c10/util/generic_math.h`), takes CPython's steps, and its NOTE [Floor
Division in Python] cites that code. `TorchLeanTest.IR.Pointwise` checks `div` in its three modes
against the bit representations of eager PyTorch's CPU results in binary32 and lists two departures,
flooring at `(-∞, 2)` and truncating at `(1, 0.1)`. `TorchLeanTest.Tensor.Elementwise` checks
`Context.remainder` against CPython 3.12's `%` at 21 operand pairs, with NumPy's NaN at the one zero
divisor.

## References

- `torch.div` (PyTorch 2.8 docs): `https://docs.pytorch.org/docs/2.8/generated/torch.div.html`
- `torch.nn.functional.gelu` (PyTorch 2.8 docs):
  `https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.gelu.html`
- Dan Hendrycks and Kevin Gimpel, 2016, "Gaussian Error Linear Units (GELUs)", arXiv:1606.08415,
  Section 2
- CPython 3.12, `Objects/floatobject.c`, `float_rem` and `_float_div_mod`:
  `https://github.com/python/cpython/blob/v3.12.0/Objects/floatobject.c`
- PyTorch 2.8.0, `c10/util/generic_math.h`, `c10::div_floor_floating`:
  `https://github.com/pytorch/pytorch/blob/v2.8.0/c10/util/generic_math.h`
-/

@[expose] public section

namespace TorchLean

/-- Rounding applied to a quotient, as the `rounding_mode` argument of `torch.div`. -/
inductive DivRounding where
  /-- True division, PyTorch's `rounding_mode=None`. -/
  | none
  /-- Truncating division, `rounding_mode="trunc"`: the flooring division of `|a|` by `|b|` with
  the sign of `a / b` (`trunc (a / b)` over the reals,
  `TorchLean.Tensor.copysign_floorDivide_abs_real`). In a binary format it is a NaN where `a / b`
  is one, `a / b` where that is infinite, and a zero with the sign of `a / b` where `|a| < |b|`, as
  in PyTorch, and `9` at `(1, 0.1)`, where PyTorch truncates the rounded quotient to `10`. -/
  | trunc
  /-- Flooring division `divFloorSchedule`, PyTorch's `rounding_mode="floor"`: the floor of
  `a / b` over the reals. In a binary format the exact remainder corrects the rounded quotient (`9`
  at `(1, 0.1)`), an infinite dividend over a finite divisor gives the infinite quotient, and a
  nonzero finite `a` over an infinite `b` of the other sign gives `-1`. -/
  | floor
  deriving Repr, DecidableEq, Inhabited

/-- The formula selected by the `approximate` argument of `torch.nn.functional.gelu`. Both formulas
are from Section 2 of Hendrycks and Gimpel (2016). -/
inductive GELUApproximation where
  /-- `x Φ(x)`, with the standard normal distribution function `Φ` written through `erf`. -/
  | none
  /-- The tanh approximation `0.5 x (1 + tanh (√(2 / π) (x + 0.044715 x³)))`. -/
  | tanh
  deriving Repr, DecidableEq, Inhabited

/--
Python's `%` from C's `fmod`, as CPython computes it for floats: the truncating remainder `r`, plus
`b` when `r` is nonzero and its sign differs from the sign of `b`, and a zero result with the sign
of `b`. `r` is zero only at a nonzero `b` that is not a NaN, so `b < 0` determines that sign. In
round to nearest `0 + r` is `+0` and `-(0 - r)` is `-0` for either zero, and both keep the
differentiation metadata of `r`.
-/
def remainderSchedule {α : Type} [Zero α] [Neg α] [Add α] [Sub α] [LT α]
    [DecidableRel (α := α) (· < ·)] [BEq α] (fmod : α → α → α) (a b : α) : α :=
  let r := fmod a b
  if r == 0 then (if b < 0 then -(0 - r) else 0 + r)
  else if decide (r < 0) != decide (b < 0) then r + b else r

/--
PyTorch's flooring division, `c10::div_floor_floating`, over the operations it uses, with the floor
of the quotient at a zero divisor and at an infinite dividend.

`fmod` is C's truncating remainder, `floor` rounds toward negative infinity, and `signedZero q` is
zero with the sign of `q`. At a zero divisor the result is `floor (a / b)`. It is also
`floor (a / b)` when the remainder is a NaN and `a / b` is not, that is, at an infinite dividend
over a finite divisor. PyTorch returns a NaN there. Otherwise the remainder corrects the quotient,
as Python's `//` does, and the final comparison with `half` repairs a quotient that rounded across
an integer. Over the reals the schedule computes `⌊a / b⌋` (`divFloorSchedule_real`). A binary
format runs it with its rounded operations, which can miss the floor by one at large quotients: in
binary64, -1463292664415432.8 over -0.46591834334263044 gives 3140663348683280, while `⌊a / b⌋` is
3140663348683281.
-/
def divFloorSchedule {α : Type} [Zero α] [One α] [Add α] [Sub α] [Div α] [LT α]
    [DecidableRel (α := α) (· < ·)] [BEq α]
    (fmod : α → α → α) (floor : α → α) (signedZero : α → α) (half : α) (a b : α) : α :=
  -- `floor` gives the quotient a rounding's zero tangent under dual execution.
  if b == 0 then floor (a / b)
  else
    let remainder := fmod a b
    let quotient := (a - remainder) / b
    let quotient :=
      if !(remainder == 0) && (decide (b < 0) != decide (remainder < 0)) then quotient - 1
      else quotient
    if !(remainder == remainder) && a / b == a / b then floor (a / b)
    else if !(quotient == 0) then
      let rounded := floor quotient
      if half < quotient - rounded then rounded + 1 else rounded
    else
      signedZero (a / b)

end TorchLean
