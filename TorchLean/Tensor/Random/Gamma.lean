/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Random

/-!
# Keyed Gamma and Beta Draws

`gamma` and `beta`, keyed tensors of gamma and beta draws with a shape parameter per entry, after
`jax.random.gamma` and `jax.random.beta`, built on `normalScalar` and `sampleNat`.

We wrote `gammaScalar` by hand from Marsaglia and Tsang (2000). For a shape `a ≥ 1` it sets
`d = a - 1/3` and `c = 1 / √(9 d)`, and an attempt draws `x` from `normalScalar` and `u` from a
unit draw, sets `v = (1 + c x)³`, and returns `d v` when `v > 0` and
`log u < x² / 2 + d (1 - v + log v)`. Their quick squeeze `u < 1 - 0.0331 x⁴` only accepts points
that this test accepts, so we leave it out and get the same draws. For `a < 1` we draw at `a + 1`
and multiply by `u ^ (1 / a)` for a further unit draw `u`, the boost they give for small shapes.
An attempt is accepted with probability above `0.95` at every shape `a ≥ 1`. After
`attempts` rejections (32 by default, so with probability below `10 ^ (-41)`) the draw is `d`
itself, which is not a sample. The draws inherit the grid and clamp of `normalScalar` and
`sampleUnit`, so their law is not exactly the gamma law.

`gammaScalar` with `log := true` is the logarithm of the same draw, `log draw + log u / a` after the
boost, which stays finite where `u ^ (1 / a)` underflows to `0`, as it does at `a = 1e-20`, and is
`-∞` only where `log u / a` itself is out of range, as at `a = 1e-320` in binary64. `betaScalar` is
`X / (X + Y)` for independent gamma draws `X` at `a` and `Y` at `b`, formed from the ratio of the
smaller draw to the larger so that no sum overflows: at `a = b = 2 ^ 1023` in binary64 both draws
are `2 ^ 1023` and the beta draw is `1 / 2`, where `X / (X + Y)` gives `0`. The share of the larger
draw is `1` minus the share of the smaller, so a draw just below `1` is not rounded up to it: at
`X = 2 ^ 53` and `Y = 1` the beta draw is `1 - 2 ^ -53`, where `1 / (1 + Y / X)` gives `1`. When
either draw is `0` it takes the ratio from their logarithms instead, as `jax.random.beta` always
does, in the form `Context.sigmoid (log X - log Y)`. It forms `log X - log Y` from the factors of
`gammaFactors` and divides the difference of the two boost logarithms once, by the smaller shape, so
that the difference keeps its sign where both quotients overflow. A unit draw `0` makes its gamma
draw `0`, below every draw at the other shape, and two unit draws `0` give `1 / 2`.

No theorem here states the law of a draw, and no test compares the draws with the gamma and beta
laws.

## References

- George Marsaglia and Wai Wan Tsang (2000), "A simple method for generating gamma variables",
  ACM Transactions on Mathematical Software 26(3), 363-372,
  `https://doi.org/10.1145/358407.358414`.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.Random

open TorchLean.Tensor
open Shape (Coord)

variable {α : Type} [Context α]

/-- The two factors of `gammaScalar`: the draw by the rejection method of Marsaglia and Tsang at
`a`, or at `a + 1` when `a < 1`, and in that case the unit draw `u` of the boost `u ^ (1 / a)`.
Attempt `k` uses the normal draw `k` of the entry's key `keyOf key.toNat linearIndex` and the unit
draw `k` of `splitmix64` of that key, and the boost the unit draw `0` of `splitmix64` of that. -/
def gammaFactors (key : UInt64) (linearIndex : Nat) (a : α) (attempts : Nat := 32) :
    α × Option α :=
  letI : DecidableRel ((· > ·) : α → α → Prop) := Algebraic.decidableGT
  let denom : Nat := (2 : Nat) ^ 32
  let entryKey := keyOf key.toNat linearIndex
  let unitKey := splitmix64 entryKey
  let boost : Bool := decide ((1 : α) > a)
  let shape := if boost then a + 1 else a
  let d := shape - 1 / 3
  let c := 1 / MathFunctions.sqrt (9 * d)
  let attempt (k : Nat) : Option α :=
    let x : α := normalScalar entryKey k
    let u : α := sampleUnit (sampleNat unitKey k denom) denom
    let t := 1 + c * x
    let v := t * t * t
    if v > 0 ∧ x * x / 2 + d * (1 - v + MathFunctions.log v) > MathFunctions.log u then
      some (d * v)
    else none
  let draw := ((List.range attempts).findSome? attempt).getD d
  (draw, if boost then some (sampleUnit (sampleNat (splitmix64 unitKey) 0 denom) denom) else none)

/-- One gamma draw of shape `a` at the entry `linearIndex` of `key`, by the rejection method of
Marsaglia and Tsang with at most `attempts` attempts and the boost `u ^ (1 / a)` when `a < 1`, the
product of `gammaFactors`. With `log := true` it is the logarithm of that draw,
`log draw + log u / a` from the factors, as `jax.random.loggamma` computes it: it stays finite
where the draw underflows to `0`, unless `log u / a` is itself out of range. -/
def gammaScalar (key : UInt64) (linearIndex : Nat) (a : α) (attempts : Nat := 32)
    (log : Bool := false) : α :=
  match gammaFactors key linearIndex a attempts, log with
  | (draw, some u), false => draw * u ^ (1 / a)
  | (draw, none), false => draw
  | (draw, some u), true => MathFunctions.log draw + MathFunctions.log u / a
  | (draw, none), true => MathFunctions.log draw

/-- A tensor of gamma draws with shape `a` entrywise: the entry at a coordinate is `gammaScalar` of
`key` at its row-major index, with the shape at that coordinate. -/
def gamma [Storage α] (key : UInt64) {s : Shape} (a : Tensor α s) : Tensor α s :=
  Tensor.ofCoordFn fun coordinate =>
    gammaScalar key (Coord.linearize coordinate).val (a coordinate)

/-- One beta draw with parameters `a` and `b` at the entry `linearIndex` of `key`: `X / (X + Y)`
for the `gammaScalar` draws `X` of `keyOf key.toNat 0` at `a` and `Y` of `keyOf key.toNat 1` at
`b`, NaN when either is NaN. Positive draws give `r / (1 + r)` for `r = X / Y` when `X ≤ Y` and
`1 - r / (1 + r)` for `r = Y / X` when `X > Y`, from a ratio of at most `1` over a sum of at most
`2`: the sum `X + Y`, which overflows to `+∞` at `X = Y = 2 ^ 1023` in binary64, is never formed.
The share `r / (1 + r)` of the smaller draw is formed first, so at `X = 2 ^ 53` and `Y = 1` the draw
is `1 - 2 ^ -53`, the binary64 number nearest `X / (X + Y)`, where `1 / (1 + Y / X)` gives `1`.
Equal draws give `1 / 2`, and an infinite `X` beside a finite `Y` gives `1`.

When `X` or `Y` is `0`, the draw is `Context.sigmoid (log X - log Y)` over the factors `(d, u)` of
`gammaFactors`. The difference is `log dX - log dY` plus the boost term `log uX / a - log uY / b`,
which is formed as `(log uX - log uY * (a / b)) / a` when `a ≤ b` and symmetrically otherwise. Its
numerator is finite, so at `a = b = 1e-320` in binary64, where both quotients overflow to `-∞`
and their difference would be NaN, the term keeps the sign of the exact difference.
A unit draw `uX = 0` gives `0`, `uY = 0` gives `1`, and both give `1 / 2`. -/
def betaScalar (key : UInt64) (linearIndex : Nat) (a b : α) : α :=
  letI : DecidableRel ((· > ·) : α → α → Prop) := Algebraic.decidableGT
  let x := gammaScalar (keyOf key.toNat 0) linearIndex a
  let y := gammaScalar (keyOf key.toNat 1) linearIndex b
  if x > 0 ∧ y > 0 then
    if x > y then
      let r := y / x
      1 - r / (1 + r)
    else
      let r := x / y
      r / (1 + r)
  else if Algebraic.isNaN x || Algebraic.isNaN y then x + y
  else
    let (drawX, unitX) := gammaFactors (keyOf key.toNat 0) linearIndex a
    let (drawY, unitY) := gammaFactors (keyOf key.toNat 1) linearIndex b
    let logRatio := MathFunctions.log drawX - MathFunctions.log drawY
    match unitX, unitY with
    | some u, some v =>
        if u > 0 ∧ v > 0 then
          let boost :=
            if a > b then (MathFunctions.log u * (b / a) - MathFunctions.log v) / b
            else (MathFunctions.log u - MathFunctions.log v * (a / b)) / a
          Context.sigmoid (logRatio + boost)
        else if u > 0 then 1
        else if v > 0 then 0
        else 1 / 2
    | some u, none => if u > 0 then Context.sigmoid (logRatio + MathFunctions.log u / a) else 0
    | none, some v => if v > 0 then Context.sigmoid (logRatio - MathFunctions.log v / b) else 1
    | none, none => Context.sigmoid logRatio

/-- A tensor of beta draws with parameters `a` and `b` entrywise: the entry at a coordinate is
`betaScalar` of `key` at its row-major index. -/
def beta [Storage α] (key : UInt64) {s : Shape} (a b : Tensor α s) : Tensor α s :=
  Tensor.ofCoordFn fun coordinate =>
    betaScalar key (Coord.linearize coordinate).val (a coordinate) (b coordinate)

end TorchLean.Random
