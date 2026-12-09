/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Transfer
public import TorchLean.Verify.CROWN.Op.Exec

/-!
# Rowwise LayerNorm derivative bounds

Positive epsilon bounds the inverse standard deviation by `1 / sqrt epsilon`. Centered input
and direction bounds then control the first differential and the mixed second differential.
Each row uses its own input box and the stored scale, and the fixed bias has zero derivative.
-/

@[expose] public section

namespace TorchLean.CROWN.LayerNorm

open TorchLean.CROWN.Graph
open TorchLean.CROWN.BoundOps
open FloatLib.Numerics (Interval)

variable {α : Type} [Storage α] [Context α]
variable [BoundOps α] [NonlinearBoundOps α]

/-- Bound each coordinate after subtracting the same row's mean. -/
def centeredRadii? {n : Nat} (bounds : Fin n → Interval α) :
    Option (Fin n → α) := do
  let _ ← Tensor.sequenceFinM fun i => Interval.ofFiniteEndpoints? (bounds i)
  let mean ← Interval.mean? bounds
  Tensor.sequenceFinM fun i => do
    let centered ← Interval.ofFiniteEndpoints?
      ⟨subDown (bounds i).lo mean.hi, subUp (bounds i).hi mean.lo⟩
    pure (Interval.absUpper centered.lo centered.hi)

/-- Upper bound on the mean of nonnegative coordinate radii. -/
def meanRadius? {n : Nat} (radius : Fin n → α) : Option α := do
  let result ← Interval.mean? fun i => ⟨0, radius i⟩
  pure result.hi

/--
Enclose one row's first and mixed-second differentials with fixed affine parameters.

For centered input `z` and centered directions `a`, `b`, `c`, the variance differentials are
`qL = 2 mean(z*a)`, `qR = 2 mean(z*b)`, and `qLR = 2 mean(a*b + z*c)`.
The inverse-square-root differential contributes both `r³ qLR / 2` and
`3 r⁵ qL qR / 4`. Keeping the latter term is essential for mixed directions.

The chain-rule algebra behind these formulas is ours. Each result is an interval `[0 - r, r]`, its
lower end rounded down, so it gives up the derivative's sign. `derivRow?_sound` proves that
a successful result on a nonempty row contains both derivatives at a lawful scalar whose literals
`2`, `3` and `4` have those real values, and `derivRow?_sound_real` drops the premise on
the literals over `ℝ`.
-/
def derivRow? {n : Nat}
    (input left right mixed : Fin n → Interval α) (gamma : Tensor α [n]) (epsilon : α) :
    Option ((Tensor α [n] × Tensor α [n]) × (Tensor α [n] × Tensor α [n])) := do
  let _ ← Interval.ofFiniteEndpoints? (.point epsilon)
  if !(epsilon > 0) then none else do
    let root ← NonlinearBoundOps.sqrtBounds (.point epsilon)
    let _ ← Interval.ofFiniteEndpoints? root
    if !(root.lo > 0) then none else do
      let reciprocal ← NonlinearBoundOps.divBounds (.point 1) root
      let _ ← Interval.ofFiniteEndpoints? reciprocal
      let t := reciprocal.hi
      let t3 := mulUp (mulUp t t) t
      let t5 := mulUp (mulUp t3 t) t
      let u ← CROWN.LayerNorm.centeredRadii? input
      let a ← CROWN.LayerNorm.centeredRadii? left
      let b ← CROWN.LayerNorm.centeredRadii? right
      let c ← CROWN.LayerNorm.centeredRadii? mixed
      let qLeft ← CROWN.LayerNorm.meanRadius? fun i => mulUp 2 (mulUp (u i) (a i))
      let qRight ← CROWN.LayerNorm.meanRadius? fun i => mulUp 2 (mulUp (u i) (b i))
      let qMixed ← CROWN.LayerNorm.meanRadius? fun i =>
        mulUp 2 (addUp (mulUp (a i) (b i)) (mulUp (u i) (c i)))
      let half ← NonlinearBoundOps.divBounds (.point 1) (.point 2)
      let threeQuarters ← NonlinearBoundOps.divBounds (.point 3) (.point 4)
      let rLeft := mulUp (mulUp half.hi t3) qLeft
      let rRight := mulUp (mulUp half.hi t3) qRight
      let rMixed := addUp (mulUp (mulUp (mulUp threeQuarters.hi t5) qLeft) qRight)
        (mulUp (mulUp half.hi t3) qMixed)
      let radii ← Tensor.sequenceFinM fun i : Fin n => do
        let scale ← Interval.ofFiniteEndpoints? (.point (gamma.getScalar i))
        let scaleRadius := Interval.absUpper scale.lo scale.hi
        let first := mulUp scaleRadius (addUp (mulUp (a i) t) (mulUp (u i) rLeft))
        let second := mulUp scaleRadius
          (addUp (addUp (mulUp (c i) t) (mulUp (a i) rRight))
            (addUp (mulUp (b i) rLeft) (mulUp (u i) rMixed)))
        let firstBounds ← Interval.ofFiniteEndpoints? ⟨subDown 0 first, first⟩
        let secondBounds ← Interval.ofFiniteEndpoints? ⟨subDown 0 second, second⟩
        pure (firstBounds, secondBounds)
      pure
        ((Tensor.ofFn fun i => (radii i).1.lo, Tensor.ofFn fun i => (radii i).1.hi),
         (Tensor.ofFn fun i => (radii i).2.lo, Tensor.ofFn fun i => (radii i).2.hi))

end TorchLean.CROWN.LayerNorm
