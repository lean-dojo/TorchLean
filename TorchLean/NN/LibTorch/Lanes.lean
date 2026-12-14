/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.NN.Optimizer.Update

/-!
# Entrywise optimizer operations on device buffers

`optim.Lanes.buffer toFloat` performs the operations of `optim.Lanes` on LibTorch buffers of one
native dtype, so an entrywise rule (`optim.Lanes.Rule`: SGD, momentum SGD, AdaGrad, RMSProp,
Adadelta, or any other) runs on the device with the step its host update runs. Every scalar the
rule passes is converted by `toFloat` and rounded to the dtype by the buffer operation, as the host
holds it in `α`, and the rule's own scalar arithmetic (`1 - alpha`, ...) happens in `α` before.
Every constant is made for the buffer it meets (`Buffer.fullLike`), so a step runs on the device of
its buffers, whatever device the thread selected.

Each tensor operation of `optim.Lanes.tensor` is one buffer operation here, in the host's order:
`Buffer.add`, `sub`, `mul`, `div`, `scale`, `sqrt` at `.clampNegative`, and the branches of
`optim.Optimizer.weightedSquare` and of `normalizedUpdate` as `Buffer.select` on the same tests.
Where every buffer operation rounds as its host operation does (IEEE 754 arithmetic in the dtype,
and binary16 and bfloat16 through binary32, which rounds as the format itself for these
operations), the device update has the bits of the host update. That correspondence is trusted
(`docs/TRUST_BOUNDARIES.md`) and tested (`TorchLeanTest.CUDA.EntrywiseOptimizer`), not proved.

`normalizedUpdate` keeps the host's range recovery: at an entry whose quotient or product loses
range by the host's flags (`Numeric.NativeFormat.quotientFlags`, `productFlags`) and whose inputs
are finite with a nonzero divisor, it takes `m lr / (σ + ε)` rounded once, which binary64
computes exactly up to its last rounding for binary32, binary16 and bfloat16 operands. The host
then gives a zero result the sign of `(m lr) / (σ + ε)`; for these formats that is already the
sign of every zero the recovery or the ordinary computation returns, the sign of a product and a
quotient of the same three values, so the device does not test it. Binary64 has no wider device
format: a binary64 entry that loses range takes the exact quotient rounded once on the device
(`Buffer.quotientAt`), and a zero there takes the sign of `(m lr) / (σ + ε)` where that is zero
too, as on the host.
-/

@[expose] public section

namespace TorchLean.LibTorch.Buffer

/-- The smallest positive normal value of a native dtype, `0` for encoded words. -/
def leastNormal : DType → Float
  | .float64 => 2.2250738585072014e-308
  | .float32 | .bfloat16 => 1.1754943508222875e-38
  | .float16 => 6.103515625e-5
  | .encoded => 0

/-- The device dtype in which every product of two values of `dtype` is exact and a quotient
rounds so that rounding it again to `dtype` rounds the exact quotient once: binary64 for binary32,
binary16 and bfloat16, `none` for binary64 and encoded words. -/
def exactWidth : DType → Option DType
  | .float32 | .float16 | .bfloat16 => some .float64
  | .float64 | .encoded => none

/-- `optim.Optimizer.weightedSquare` on a buffer: `(x * x) * w` where the square is finite and
`(x * w) * x` elsewhere, the test being the host's `x * x - x * x == 0`, which holds exactly where
that difference is not a NaN. -/
def weightedSquare (x : Buffer) (w : Float) : Buffer :=
  let squared := Buffer.mul x x
  let difference := Buffer.sub squared squared
  Buffer.select (Buffer.le difference difference) (Buffer.scale squared w)
    (Buffer.mul (Buffer.scale x w) x)

/-- `optim.Optimizer.normalizedUpdate lr eps` on buffers, the module docstring's computation:
`(m / (σ + ε)) lr`, and with `recover` the exact value rounded once at every entry that loses
range with finite inputs and a nonzero divisor: in binary32, binary16 and bfloat16 computed in
`exactWidth` and rounded to the dtype, in binary64 by `Buffer.quotientAt`, with a zero there taking
the sign of `(m lr) / (σ + ε)` where that is zero too, as the host's does. `lrZero` and `lrFinite`
say whether `lr` is zero and finite in `α`. -/
def normalizedUpdate (recover lrZero lrFinite : Bool) (lr eps : Float) (m root : Buffer) :
    Buffer :=
  let denominator := Buffer.add root (fullLike root eps)
  let quotient := Buffer.div m denominator
  let ordinary := Buffer.scale quotient lr
  let dtype := Buffer.dtype m
  match recover && lrFinite, exactWidth dtype, dtype with
  | true, none, .encoded | false, _, _ => ordinary
  | true, wide?, _ =>
    let zero := fullLike m 0
    let one := fullLike m 1
    let least := fullLike m (leastNormal (Buffer.dtype m))
    let infinity := fullLike m (1 / 0)
    -- Predicates are `1` or `0` in the dtype: `mul` is their conjunction and `maximum` their
    -- disjunction.
    let small (z : Buffer) := Buffer.lt (Buffer.abs z) least
    let finite (z : Buffer) := Buffer.lt (Buffer.abs z) infinity
    let nonzero (z : Buffer) := Buffer.lt zero (Buffer.abs z)
    let negation (p : Buffer) := Buffer.sub one p
    -- `quotientFlags`: below the normal range with a nonzero dividend, or not finite.
    let quotientFlag := Buffer.maximum (Buffer.mul (small quotient) (nonzero m))
      (negation (finite quotient))
    -- `productFlags`: below the normal range with two nonzero factors, or not finite.
    let productFlag := Buffer.maximum
      (if lrZero then zero else Buffer.mul (small ordinary) (nonzero quotient))
      (negation (finite ordinary))
    let defined := Buffer.mul (finite m) (Buffer.mul (finite denominator) (nonzero denominator))
    let repair := Buffer.mul (Buffer.maximum quotientFlag productFlag) defined
    match wide? with
    | some wide =>
      let exact := Buffer.cast
        (Buffer.div (Buffer.scale (Buffer.cast m wide) lr) (Buffer.cast denominator wide)) dtype
      Buffer.select repair exact ordinary
    | none =>
      let recovered := Buffer.quotientAt ordinary repair m (fullLike m lr) denominator
      let reordered := Buffer.div (Buffer.scale m lr) denominator
      Buffer.select (Buffer.mul (Buffer.eq recovered zero) (Buffer.eq reordered zero)) reordered
        recovered

end TorchLean.LibTorch.Buffer

namespace TorchLean.optim

open TorchLean.LibTorch

/-- The entrywise operations of `optim.Lanes` on LibTorch buffers of a native dtype, with the
scalars of `α` converted by `toFloat` (the module docstring states the correspondence with
`optim.Lanes.tensor`). The buffers of one operation must be on one device, which may be any device:
each constant is made on the device of the buffer it meets (`Buffer.fullLike`). -/
def Lanes.buffer {α : Type} [Context α] (toFloat : α → Float) : optim.Lanes α Buffer where
  add := Buffer.add
  sub := Buffer.sub
  mul := Buffer.mul
  div := Buffer.div
  scale x c := Buffer.scale x (toFloat c)
  square x := Buffer.mul x x
  sqrt x := Buffer.sqrt x .clampNegative
  shiftedRoot c x := Buffer.sqrt (Buffer.add x (Buffer.fullLike x (toFloat c))) .clampNegative
  weightedSquare x w := Buffer.weightedSquare x (toFloat w)
  normalizedUpdate lr eps m root :=
    Buffer.normalizedUpdate (Numeric.QuotientArithmetic.supported (α := α))
      (Algebraic.isZero lr) (Context.isFinite lr) (toFloat lr) (toFloat eps) m root

end TorchLean.optim
