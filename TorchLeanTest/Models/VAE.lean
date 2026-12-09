/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Latent
public import TorchLean.NN.Autograd.Function
public import TorchLeanTest.Harness.Exact

/-!
# The VAE's KL term against binary128

`run` evaluates `VAE.klToStandard` of one coordinate `(μ, v)` in native `Float` and `Float32` and
compares it with `(μ² + expm1x v) / 2` in binary128, where `expm1x` rounds `exp v - 1 - v` once.
The points are exact in binary32: both signs of `v`, `|v| < 1`, where the variance part is
`sinh h cosh h - h + sinh² h` at `h = v/2`, the clamp's edges `|v| = 1`, `|v| > 1`, the tiny
`v = 2^-30` and `v = 89`, whose value is finite in `Float32`. Two more points are checked in
`Float` only: `v = 710` and `μ = 2^512`, whose values `1.117e308` and `2^1023` are finite although
`e^v` and `μ²` are not.

* For `|v| < 1` the error is a few units of roundoff `ε` of the result plus one of `v` (the
  rounding of `sinh h cosh h`, which cancels against `h`), and the check allows
  `8 ε |ref| + 2 ε |v|`. At `v = 2^-30` and `μ = 0` the value must also be nonzero: the reference
  is about `2^-62`, where `exp v - 1 - v` rounds to `0`.
* For `|v| ≥ 1` the value passes through a dozen roundings of intermediate values at most
  `|ref| + |v| + 2`, and the check allows `16 ε (|ref| + |v|)`.
* The `Float` tape gradient in the log-variance is `(e^v - 1) / 2` within `16 ε |ref| + 4 ε`, with
  the reference `expm1 v / 2` rounded once in binary128. The forward tangent of the `Dual Float`
  interpreter at `v = 3/4` in the direction `7 · 2^1021` is the slope times the direction, about
  `8.79e307`, within `16 ε |ref|`.
* Two coordinates `μ = 2^-537` at zero log-variance, summed, give `2^-1074` in `Float`, where
  each halved mean part `(μ/2) μ` rounds to zero.
* At the edges an overflowing value gives `+∞`, as do `v = 711` in `Float`, `v = 90` in `Float32`
  and `v = -∞`; `v = +∞` gives the NaN of `∞ - ∞`, and a NaN mean or log-variance gives NaN.
-/

@[expose] public section

namespace TorchLeanTest.Models.VAE

open TorchLean
open TorchLeanTest.Harness.Exact
open FloatLib.Floats (ExecFloat)

/-- `klToStandard` of the one coordinate `(mu, logvar)` in the pure interpreter. -/
def klOne {α : Type} [Storage α] [Context α] (mu logvar : α) : α :=
  Tensor.item (VAE.klToStandard (m := Id) (α := α) (Tensor.full [1] mu) (Tensor.full [1] logvar))

/-- The rational value of a finite `Float`. -/
def expectNear.rational (x : Float) : Option ℚ :=
  ExecFloat.Binary.toRat? (wideOfFloat x)

/-- `f v` rounded once in binary128, as a rational. -/
def wide (f : Wide → Wide) (v : ℚ) : ℚ :=
  (ExecFloat.Binary.toRat? (f (v : Wide))).getD 0

/-- Fail unless `actual` is finite and within `tolerance` of `expected`. -/
def expectNear (label : String) (actual : Float) (expected tolerance : ℚ) : IO Unit := do
  let some value := expectNear.rational actual
    | throw <| IO.userError s!"{label}: {actual}, reference {(expected : Float)}"
  unless |value - expected| ≤ tolerance do
    throw <| IO.userError s!"{label}: {actual}, reference {(expected : Float)}"

/-- `klToStandard` of one coordinate at the mean `mu`, as a function of the log-variance. -/
def run.checkPoint.klOfLogvar {m : Type → Type} [Monad m] [Ops (m := m) (α := Float)] (mu : Float)
    (logvar : Ops.Ref (m := m) (α := Float) [1]) : m (Ops.Ref (m := m) (α := Float) []) := do
  VAE.klToStandard (← Ops.const (Tensor.full [1] mu)) logvar

/-- The means and log-variances of the checks, exact in binary32. -/
def run.points : List (ℚ × ℚ) :=
  [(0, 1 / 2 ^ 30), (0, -1 / 2 ^ 30), (3 / 4, 1 / 2 ^ 30), (0, 1 / 2), (3 / 4, -1 / 2),
    (0, 3 / 4), (0, 1023 / 1024), (-1 / 2, -1023 / 1024), (0, 1), (1 / 4, -1), (3 / 4, 3),
    (0, -3), (0, 20), (1 / 2, -20), (0, 89)]

/-- The means and log-variances checked in `Float` only, exact in binary64. -/
def run.floatPoints : List (ℚ × ℚ) :=
  [(0, 710), (2 ^ 512, 0)]

/-- The value of `klToStandard` at `(mu, logvar)` in `Float`, and in `Float32` where `float32`
holds, and its `Float` gradient in the log-variance against binary128. -/
def run.checkPoint (mu logvar : ℚ) (float32 : Bool := true) : IO Unit := do
  let expected := (mu ^ 2 + wide Context.expm1x logvar) / 2
  let label := s!"KL at mu = {(mu : Float)}, logvar = {(logvar : Float)}"
  let tolerance (ε : ℚ) : ℚ :=
    if |logvar| < 1 then 8 * ε * |expected| + 2 * ε * |logvar|
    else 16 * ε * (|expected| + |logvar|)
  let muFloat := floatOfRat mu
  let logvarFloat := floatOfRat logvar
  expectNear s!"{label} in Float" (klOne muFloat logvarFloat) expected (tolerance (1 / 2 ^ 53))
  if float32 then
    expectNear s!"{label} in Float32" (klOne muFloat.toFloat32 logvarFloat.toFloat32).toFloat
      expected (tolerance (1 / 2 ^ 24))
  let program : Program Float [[1]] [] := fun logvar => checkPoint.klOfLogvar muFloat logvar
  let gradient ← autograd.grad program (Tensor.full [1] logvarFloat)
  let slope := wide Context.expm1 logvar / 2
  expectNear s!"{label}: gradient in logvar" (gradient.toArray[0]!) slope
    (16 / 2 ^ 53 * |slope| + 4 / 2 ^ 53)

/-- The checks of `klToStandard` at `run.points`, near the prior and at the edges. -/
def run : IO Unit := do
  for (mu, logvar) in run.points do
    run.checkPoint mu logvar
  for (mu, logvar) in run.floatPoints do
    run.checkPoint mu logvar (float32 := false)
  let direction : ℚ := 7 * 2 ^ 1021
  let tangent := wide Context.expm1 (3 / 4) / 2 * direction
  expectNear "KL tangent at logvar = 3/4 in the direction 7 * 2^1021"
    (klOne (⟨0, 0⟩ : Dual Float) ⟨3 / 4, floatOfRat direction⟩).tangent tangent
    (16 / 2 ^ 53 * |tangent|)
  let nearPrior := klOne (0 : Float) (floatOfRat (1 / 2 ^ 30))
  unless nearPrior > 0 do
    throw <| IO.userError s!"KL at logvar = 2^-30: {nearPrior}, expected about 2^-62"
  let tinySum := Tensor.item (VAE.klToStandard (m := Id) (α := Float)
    (Tensor.full [2] (Float.scaleB 1 (-537))) (Tensor.full [2] 0) .sum)
  unless tinySum == Float.scaleB 1 (-1074) do
    throw <| IO.userError s!"KL sum at mu = [2^-537, 2^-537]: {tinySum}, expected 2^-1074"
  let inf : Float := 1 / 0
  let nan : Float := 0 / 0
  let edges : List (String × Float × Bool) :=
    [("Float logvar 711", klOne 0 711, true), ("Float logvar -∞", klOne 0 (-inf), true),
      ("Float32 logvar 90", (klOne (0 : Float32) 90).toFloat, true),
      ("Float logvar +∞", klOne 0 inf, false), ("Float NaN mean", klOne nan 0, false),
      ("Float NaN logvar", klOne 0 nan, false),
      ("Float32 NaN mean", (klOne ((0 : Float32) / 0) 0).toFloat, false)]
  for (label, value, infinite) in edges do
    unless if infinite then value == inf else value.isNaN do
      throw <| IO.userError s!"KL at {label}: {value}, expected {if infinite then "+∞" else "NaN"}"
  IO.println s!"  VAE KL: {run.points.length} points in Float and Float32, \
    {run.floatPoints.length} in Float, the Float gradient and one tangent within the binary128 \
    bounds, nonzero near the prior, the least subnormal sum, {edges.length} edges"

end TorchLeanTest.Models.VAE
