/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Normalization.LayerNorm
public import TorchLean.Tensor.Reduce.Axes
public import TorchLean.Tensor.Reduce

/-!
# RMS normalization (spec layer)

`Normalization.rmsFibers` divides every fiber of a tensor over some axes by its root mean square
and gives the inverse root mean square of each fiber with it. `Tensor.rmsNorm`
(`TorchLean.Tensor.Layers.Normalization`) is its first component times the gain.
`RMSNorm.backward` and `RMSNorm.jvp`, the VJP and JVP of RMS normalization over the last axis of a
`(rows, cols)` matrix, read the statistics of `Normalization.rmsStatistics` that `rmsFibers`
normalizes with, so a reverse or tangent rule normalizes as its forward does.

The map `x ↦ x / sqrt (mean (x * x) + epsilon)` of a row has the Jacobian
`(1 / r) (I - xHat xHatᵀ / cols)` for the root `r` and the normalized row `xHat`, which is
symmetric. So the tangent and the cotangent of a row both go through
`RMSNorm.rowDifferential`, which is `(1 / r) (d - xHat ⊙ mean (d ⊙ xHat))` in real arithmetic,
with the gain applied before it in the reverse rule and after it in the tangent rule, each entry in
range-checked arithmetic. The differential uses the two terms of the scaled mean square separately,
not their rounded sum, so the regularizer's contribution to the derivative along the row is not lost
where that sum absorbs the regularizer.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-- The fibers of `x` over the axes `dims` divided by a scale, with the scale and the two terms of
the scaled mean square of each fiber. The scale is `maximum (maxAbs fiber) (sqrt |epsilon|)` (IEEE
maximum, gradient stopped), and the terms are the mean of the squared scaled fiber and the scaled
regularizer `epsilon / scale / scale`. The mean is the sum in `order` divided by the size of the
fiber, or by one for an empty fiber, in one `Algebraic.divNat`, so the size is not cast to the
scalar; with `mean := false` the first term is the sum itself. The squared scaled entries are at
most one, so no unscaled square is summed. -/
def Normalization.rmsStatistics (x : Tensor α s) (dims : List (Fin s.rank)) (epsilon : α)
    (order : ReduceOrder := .leftFold) (mean : Bool := true) :
    Tensor α s × Tensor α (s.eraseAxes dims) × Tensor α (s.eraseAxes dims) ×
      Tensor α (s.eraseAxes dims) :=
  let n := Shape.size (s.selectAxes dims)
  let regularizer := Tensor.full (s.eraseAxes dims) epsilon
  let largest : Tensor α (s.eraseAxes dims) := Tensor.ofCoordFn fun o =>
    Tensor.maxAbs (Tensor.ofFn fun i : Fin n =>
      x (s.reduceSource dims false o (Shape.Coord.unlinearize i)))
  let scale := Tensor.map Context.detach (Tensor.maximum largest
    (Tensor.sqrt (Tensor.abs regularizer) .clampNegative))
  let scaled := x / Tensor.broadcast scale s (s.keptAxis dims) (s.broadcastDims_eraseAxes dims)
  let squares := Tensor.reduce .sum (Tensor.square scaled) dims false (order := order)
  let meanSquared : Tensor α (s.eraseAxes dims) :=
    if mean then Tensor.map (Algebraic.divNat · (if n = 0 then 1 else n)) squares else squares
  (scaled, scale, meanSquared, (regularizer / scale) / scale)

/-- The fibers of `x` over the axes `dims` divided by their root mean square, with the inverse root
mean square of each fiber, from the scaled fibers of `rmsStatistics`: each is divided by
`rms = sqrt (m + epsilon / scale / scale)` for the two terms of its scaled mean square, and the
inverse root is `1 / rms / scale`. In real arithmetic with a positive `epsilon` the scale cancels:
the fibers are `x / sqrt (mean (x * x) + epsilon)` and the inverse roots
`1 / sqrt (mean (x * x) + epsilon)`. With `mean := false` the sum of squares takes the place of the
mean, the L2 normalization of each fiber that `Tensor.normalizeL2` applies to a whole tensor. -/
def Normalization.rmsFibers (x : Tensor α s) (dims : List (Fin s.rank)) (epsilon : α)
    (order : ReduceOrder := .leftFold) (mean : Bool := true) :
    Tensor α s × Tensor α (s.eraseAxes dims) :=
  let statistics := Normalization.rmsStatistics x dims epsilon order mean
  let denominator := Tensor.sqrt (statistics.2.2.1 + statistics.2.2.2)
  (statistics.1 / Tensor.broadcast denominator s (s.keptAxis dims) (s.broadcastDims_eraseAxes dims),
    (Tensor.full _ 1 / denominator) / statistics.2.1)

/-- The differential of RMS normalization of rows at `d ⊙ inner`, times `outer`, from the scaled
rows `scaled`, the two terms `meanSquared` and `regularizer` of their mean squares, and the root and
the scale that `Normalization.rmsFibers` divides by (`Normalization.rmsStatistics` over the last
axis). Entry `(i, j)` is
`outer j * ((D i j * meanSquared i - scaled i j * S i) / total i + D i j * regularizer i / total i)`
divided by `root i` and then by `scale i`, for `D = d ⊙ inner`, `total = meanSquared + regularizer`
and the mean `S i` of row `i` of `D ⊙ scaled`. In real arithmetic with a positive `epsilon` it is
`outer ⊙ invRms ⊙ (D - xHat ⊙ mean (D ⊙ xHat))` for the normalized rows `xHat` and the inverse
roots `invRms`, so the reverse rule passes the gain as `inner` and the tangent rule as `outer`. The
regularizer's term is kept out of the projection, so it is not cancelled where `total` rounds the
regularizer away. In a one-column row whose entry is at least `sqrt |epsilon|` in magnitude the
scaled entry is `±1` and the projection is exactly zero.

Each entry, and each product of `D ⊙ scaled`, is computed in checked arithmetic, and where a step
loses range it is its exact value rounded once (`Numeric.QuotientArithmetic.rational`). The entry
is one such value because no fixed order of its factors keeps every finite entry. In binary64 the
row `[0]` with `epsilon = 4` has the root `1` and the scale `2`, and at the gain `2` and the seed
`2^1023` the entry is `2^1023` where `D` overflows; with `epsilon = 1/4` the scale is `1/2`, and at
the gain `2^1023` and the seed `1/2` the entry is `2^1023` where the gain times the inverse root
`2` overflows. The row `[1/2]` with `epsilon = 1/4` has the root `√2` and the scale `1/2`, and at
the gain `1` and the largest finite seed `M` the entry is `M / √2`, where the seed times the
inverse root `√2` overflows before the projection halves it. The root is read, not the inverse
root, which overflows at a subnormal scale where the entry need not. The mean `S i` is the row's
sum divided by `cols` in one `Algebraic.divNat`, and where that is not finite the sum of the
products each divided by `cols`: in binary64 the row `[1, 1]` with `epsilon = 1` along
`[2^1023, 2^1023]` sums to `2^1024`, where the mean is `2^1023` and the entries are about
`3.18e307`. Carriers without checked arithmetic compute the same formulas in their own
arithmetic. -/
def RMSNorm.rowDifferential {rows cols : Nat} (d : Tensor α [rows, cols])
    (inner outer : Tensor α [cols]) (scaled : Tensor α [rows, cols])
    (meanSquared regularizer root scale : Tensor α [rows]) : Tensor α [rows, cols] :=
  let products : Tensor α [rows, cols] := Tensor.ofCoordFn fun c =>
    let g := inner (c.2.1, ())
    Numeric.QuotientArithmetic.rational (fun v => v 0 * v 1 * v 2) ![d c, g, scaled c]
      fun _ => d c * g * scaled c
  let rowSum := fun t : Tensor α [rows, cols] =>
    castShape (target := [rows]) (reduce .sum t [⟨1, Nat.one_lt_two⟩] false)
      (Shape.reduce_singleton _ _)
  let means := Tensor.orFinite (Tensor.map (Algebraic.divNat · cols) (rowSum products)) fun _ =>
    rowSum (Tensor.map (Algebraic.divNat · cols) products)
  Tensor.ofCoordFn fun c =>
    let g := inner (c.2.1, ())
    let o := outer (c.2.1, ())
    let z := scaled c
    let m := means (c.1, ())
    let q := meanSquared (c.1, ())
    let e := regularizer (c.1, ())
    let r := root (c.1, ())
    let t := scale (c.1, ())
    Numeric.QuotientArithmetic.rational
      (fun v =>
        v 2 * ((v 0 * v 1 * v 5 - v 3 * v 4) / (v 5 + v 6) + v 0 * v 1 * v 6 / (v 5 + v 6)) / v 7 /
          v 8)
      ![d c, g, o, z, m, q, e, r, t]
      fun _ => o * ((d c * g * q - z * m) / (q + e) + d c * g * e / (q + e)) / r / t

/-- Backward/VJP of RMS normalization with the gain `scale` over the last axis of a `(rows, cols)`
matrix, from the forward's statistics (`Normalization.rmsStatistics`) with the mean summed in
`order`: the input gradient is `RMSNorm.rowDifferential` of `outputGradient` with the gain inside
the projection, at the root and the scale that `Normalization.rmsFibers` divides by, and the gain
gradient the sum over the rows of `outputGradient ⊙ xHat`, a left fold. Every extent is allowed:
with no rows the gain gradient is zero, and with no columns both results are empty. -/
def RMSNorm.backward {rows cols : Nat} (input : Tensor α [rows, cols]) (scale : Tensor α [cols])
    (outputGradient : Tensor α [rows, cols]) (epsilon : α := normalizationEpsilon)
    (order : ReduceOrder := .leftFold) : Tensor α [rows, cols] × Tensor α [cols] :=
  let statistics := Normalization.rmsStatistics input [⟨1, Nat.one_lt_two⟩] epsilon order
  let normalized := Normalization.rmsFibers input [⟨1, Nat.one_lt_two⟩] epsilon order
  let root := Tensor.sqrt (statistics.2.2.1 + statistics.2.2.2)
  (RMSNorm.rowDifferential outputGradient scale (Tensor.full _ 1) statistics.1 statistics.2.2.1
      statistics.2.2.2 root statistics.2.1,
    castShape (reduce .sum (outputGradient * normalized.1) [⟨0, Nat.two_pos⟩] false)
      (Shape.reduce_singleton _ _))

/-- Forward-mode JVP of RMS normalization with the gain `gamma` over the last axis of a
`(rows, cols)` matrix: `RMSNorm.rowDifferential` of `tangent` with the gain outside the
projection, as in `RMSNorm.backward`, its reverse-mode counterpart, plus `xHat ⊙ dgamma`, from
the forward's statistics (`Normalization.rmsStatistics`) and normalized rows `xHat`
(`Normalization.rmsFibers`) with the mean summed in `order`. Every extent is allowed; with no rows
or no columns the tangent is empty. -/
def RMSNorm.jvp {rows cols : Nat} (x tangent : Tensor α [rows, cols])
    (gamma dgamma : Tensor α [cols]) (epsilon : α := normalizationEpsilon)
    (order : ReduceOrder := .leftFold) : Tensor α [rows, cols] :=
  let statistics := Normalization.rmsStatistics x [⟨1, Nat.one_lt_two⟩] epsilon order
  let normalized := Normalization.rmsFibers x [⟨1, Nat.one_lt_two⟩] epsilon order
  have h : Shape.CanBroadcastTo [cols] [rows, cols] :=
    .expand_dims (.dim_eq .scalar)
  RMSNorm.rowDifferential tangent (Tensor.full _ 1) gamma statistics.1 statistics.2.2.1
      statistics.2.2.2 (Tensor.sqrt (statistics.2.2.1 + statistics.2.2.2)) statistics.2.1 +
    normalized.1 * Tensor.broadcast dgamma _ h.dims h.broadcastDims

end TorchLean
