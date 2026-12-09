/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.MLP
public import TorchLeanExamples.Verification.ODE.Parse
public import TorchLeanExamples.Verification.PINN
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Model

/-!
# Host interval bounds against exact references

The interval passes in `Float` run on `BoundOps.host` and `NonlinearBoundOps.host`
(`TorchLean.Verify.CROWN.BoundOps`): each operation rounds to nearest in binary64 and then steps one
value outward. No `LawfulBoundOps` instance covers Lean's `Float`, so no theorem proves these bounds
sound, and `run` compares them with references computed independently of the passes:

- `checkMLP`: the box `MLP.boundIBP layer1 layer2 inputBox` of a two-layer ReLU network against
  the same propagation over `ℚ` in the center-radius form of Gowal et al., Eq. (6). Each `Float`
  endpoint lies outside the exact one, by at most the limit `widening` derives.
- `checkTangents`: the `Float` tangent graph of the reference PINN of input dimension `1`
  (`Derivatives.ofGraph`) against the value, first and second derivatives of the same network,
  evaluated as a jet in binary128, at points where the second derivative is not small. Its
  interval pass gives a finite box at outputs `0`, `1` and `3` over an input box, and each box
  contains the jet at nine points of the input box.
- `checkQuotient`: `t / u` on `t ∈ [1, 2]` and `u ∈ [4, 8]` through the ODE evaluator
  (`ODE.AST.Arith.eval`) is `[1/8 - 2^-56, 1/2 + 2^-53]`, the exact quotients `1/8` and `1/2`
  each moved to the adjacent binary64 value outside.
-/

@[expose] public section

namespace TorchLeanTest.Verification.HostBounds

open TorchLean
open TorchLean.CROWN
open TorchLeanExamples.Verification
open TorchLeanExamples.Verification.PINN
open TorchLeanTest.Harness.Exact (Wide wideOfFloat)
open TorchLeanTest.Harness.Model (readValue readValues readBack)

/-! ## Two-layer ReLU network -/

/-- The first layer, `3 → 6`. -/
def layer1 : Linear Float 3 6 :=
  { weight := [[0.5, -0.25, 0.75], [-0.6, 0.3, 0.1], [0.2, 0.9, -0.4], [-0.35, -0.7, 0.55],
      [0.8, 0.15, -0.65], [-0.1, 0.45, 0.3]]
    bias := [0.1, -0.2, 0.05, 0.3, -0.15, 0.25] }

/-- The second layer, `6 → 2`. -/
def layer2 : Linear Float 6 2 :=
  { weight := [[0.7, -0.5, 0.3, 0.6, -0.2, 0.4], [-0.3, 0.8, -0.6, 0.1, 0.5, -0.7]]
    bias := [0.05, -0.1] }

/-- The center of the input box. -/
def point : Tensor Float [3] := [0.3, -0.7, 1.1]

/-- The box `point ± 1/8`, each endpoint rounded to nearest in `Float`. -/
def inputBox : Box Float [3] :=
  { lo := Tensor.map (· - 0.125) point, hi := Tensor.map (· + 0.125) point }

/-- Interval propagation through `W x + b` over `ℚ` in center-radius form, Gowal et al. Eq. (6):
the box `W c + b ∓ |W| r` of the center `c` and radius `r` of the box `[lo, hi]`, with `W` the
rows of `w`, `n` entries each, for `n` the size of `lo`. -/
def centerRadius (w b lo hi : Array ℚ) : Array ℚ × Array ℚ :=
  let n := lo.size
  let center := (Array.range n).map fun j => (lo[j]! + hi[j]!) / 2
  let radius := (Array.range n).map fun j => (hi[j]! - lo[j]!) / 2
  let row (i : Nat) (f : ℚ → ℚ) (v : Array ℚ) (init : ℚ) :=
    (List.range n).foldl (fun sum j => sum + f w[i * n + j]! * v[j]!) init
  let mid := (Array.range b.size).map fun i => row i id center b[i]!
  let spread := (Array.range b.size).map fun i => row i (|·|) radius 0
  ((Array.range b.size).map fun i => mid[i]! - spread[i]!,
    (Array.range b.size).map fun i => mid[i]! + spread[i]!)

/-- `|W| x + |b|` for `W` the rows of `w`, `n` entries each, for `n` the size of `x`. -/
def absoluteLayer (w b x : Array ℚ) : Array ℚ :=
  (Array.range b.size).map fun i =>
    (List.range x.size).foldl (fun sum j => sum + |w[i * x.size + j]!| * x[j]!) |b[i]!|

/-- The limit of the distance from an endpoint of `MLP.boundIBP` in `Float` to the exact one, at
the absolute network value `scale`. One host operation errs by at most `u |x| + 2^-1073` from the
exact result `x` of its operands, with `u = 2^-51`: rounding to nearest errs by at most `2^-53 |x|`
or, below the normal range, `2^-1075`, and the outward step adds one gap of the rounded value. A
product passes through at most `k = 8` operations, its own, the six additions of the fold, which
starts at `0`, and the bias, so each layer errs by at most `γ` times its absolute value, with
`γ = k u / (1 - k u)`. The ReLU keeps the error of the hidden box, and the second layer adds its
own, which gives `((1 + γ)² - 1) A` at the absolute network value `A`. The term `2^-1060` bounds the
sum of the absolute errors `2^-1073` below the normal range. -/
def widening (scale : ℚ) : ℚ :=
  let u : ℚ := 1 / 2 ^ 51
  let γ := 8 * u / (1 - 8 * u)
  ((1 + γ) ^ 2 - 1) * scale + 1 / 2 ^ 1060

/-- `MLP.boundIBP layer1 layer2 inputBox` in `Float` against the center-radius form over `ℚ` of
the exact input box, with ReLU on the hidden endpoints: each `Float` endpoint is outside the exact
one, so the box encloses the exact one, and by at most `widening A`, with
`A = |W₂| (|W₁| s + |b₁|) + |b₂|` and `s` the larger magnitude of the two endpoints of each input.
The limit is a tightness check: it is derived by hand in `widening`, not proved, and a change of
the host bound operations that widens the box soundly can exceed it. -/
def checkMLP : IO Unit := do
  let w1 ← readBack "layer1 weight" layer1.weight
  let b1 ← readBack "layer1 bias" layer1.bias
  let w2 ← readBack "layer2 weight" layer2.weight
  let b2 ← readBack "layer2 bias" layer2.bias
  let lo ← readBack "input box" inputBox.lo
  let hi ← readBack "input box" inputBox.hi
  let (hiddenLo, hiddenHi) := centerRadius w1 b1 lo hi
  let (exactLo, exactHi) := centerRadius w2 b2 (hiddenLo.map (max · 0)) (hiddenHi.map (max · 0))
  let box := MLP.boundIBP layer1 layer2 inputBox
  let floatLo ← readBack "MLP.boundIBP" box.lo
  let floatHi ← readBack "MLP.boundIBP" box.hi
  let size := (Array.range lo.size).map fun j => max |lo[j]!| |hi[j]!|
  let scale := absoluteLayer w2 b2 (absoluteLayer w1 b1 size)
  for i in [0:2] do
    let below := exactLo[i]! - floatLo[i]!
    let above := floatHi[i]! - exactHi[i]!
    let limit := widening scale[i]!
    Harness.expect
      s!"MLP.boundIBP output {i}: the Float box is {Harness.Exact.floatOfRat below} below and \
        {Harness.Exact.floatOfRat above} above the exact box, allowed 0 to \
        {Harness.Exact.floatOfRat limit}"
      (0 ≤ below && below ≤ limit && 0 ≤ above && above ≤ limit)

/-! ## Tangents of the reference PINN -/

/-- The units of a network with their first and second derivatives along the input. -/
structure Jet where
  /-- The units' values. -/
  value : Array Wide
  /-- Their first derivatives. -/
  first : Array Wide
  /-- Their second derivatives. -/
  second : Array Wide

/-- `tanh z` in binary128 as `e / (e + 2)` with `e = expm1 (2 z)`, from FloatLib's correctly
rounded `expm1`, so that the reference shares no code with the `tanh` of the graph. -/
def tanhWide (z : Wide) : Wide :=
  let e := Context.expm1 (2 * z)
  e / (e + 2)

/-- A linear layer on a jet: `z = W v + b`, `z' = W v'` and `z'' = W v''`. -/
def Jet.affine (l : SomeLinear Wide) (j : Jet) : Jet :=
  let w := l.layer.weight.toArray
  let row (v : Array Wide) (i : Nat) :=
    (List.range l.inDim).foldl (fun sum k => sum + w[i * l.inDim + k]! * v[k]!) 0
  { value := (Array.range l.outDim).map fun i => row j.value i + l.layer.bias.toArray[i]!
    first := (Array.range l.outDim).map (row j.first)
    second := (Array.range l.outDim).map (row j.second) }

/-- `tanh` on a jet: with `t = tanh z` and `s = 1 - t²`, `t' = s z'` and `t'' = s z'' - 2 t s z'²`.
-/
def Jet.tanh (j : Jet) : Jet :=
  let t := j.value.map tanhWide
  let s (i : Nat) := 1 - t[i]! * t[i]!
  { value := t
    first := (Array.range t.size).map fun i => s i * j.first[i]!
    second := (Array.range t.size).map fun i =>
      s i * j.second[i]! - 2 * t[i]! * s i * (j.first[i]! * j.first[i]!) }

/-- `u`, `u'` and `u''` of the tanh network `layers` at `x`: the layers in order, with `tanh`
between consecutive ones. -/
def jet (layers : Array (SomeLinear Wide)) (x : Wide) : Array Wide := Id.run do
  let mut j : Jet := ⟨#[x], #[1], #[0]⟩
  for h : k in [0:layers.size] do
    j := j.affine layers[k]
    if k + 1 < layers.size then
      j := j.tanh
  #[j.value[0]!, j.first[0]!, j.second[0]!]

/-- The outputs of the tangent graph `D` at the input `x` and the direction `1`, each read as a
scalar: `u`, `u'`, `u'` and `u''`. -/
def outputs (D : Derivatives Float) (x : Float) : IO (Array Float) := do
  let values ← IO.ofExcept (D.graph.eval D.payload
    [⟨.value [1], Tensor.full [1] x⟩, ⟨.value [1], Tensor.full [1] 1⟩])
  values.toArray.mapM fun v => do
    let some y := (← IO.ofExcept v.toSomeTensor).tensor.toArray[0]?
      | throw <| IO.userError "the tangent graph has an empty output"
    pure y

/-- The tangent graph of `(referenceArch 1).toGraph (referenceLayers 1)` in `Float` against the
binary128 jet of the same layers, read exactly into binary128 (`wideOfFloat`). At the points
`-1`, `0`, `1/2` and `1` the four outputs are within `10^-12` of `u`, `u'`, `u'` and `u''`, the
values are below `30` and `|u''|` is above `10^-2`. Each output passes through three layers of at
most 16 rounded products and sums and two `tanh`, so it differs from the jet by a few hundred
roundings of values below `30`, under `10^-12`. Over the input box `[7/16, 9/16]` the interval
pass gives finite boxes at outputs `0`, `1` and `3`, which contain `u`, `u'` and `u''` at the nine
points `7/16 + k/64`. -/
def checkTangents : IO Unit := do
  let layers : Array (SomeLinear Float) := referenceLayers 1
  let wide := layers.map fun l => { l with layer := l.layer.map wideOfFloat }
  let (G, P) ← IO.ofExcept ((referenceArch 1).toGraph layers)
  let D ← IO.ofExcept (Derivatives.ofGraph G P)
  Harness.expect "the reference PINN: no second tangent graph" D.hasSecond
  for x in [-1, 0, 0.5, 1] do
    let closed ← readValues s!"the binary128 jet at {x}" (jet wide (wideOfFloat x))
    Harness.expect s!"the binary128 jet at {x}: a value of 30 or more"
      (closed.all fun q => |q| < 30)
    Harness.expect s!"the binary128 jet at {x}: |u''| at most 1/100" (1 / 100 < |closed[2]!|)
    let values ← readValues s!"the tangent graph at {x}" (← outputs D x)
    let expected := #[closed[0]!, closed[1]!, closed[1]!, closed[2]!]
    Harness.expect s!"the tangent graph at {x}: {values.size} outputs, expected 4"
      (values.size == 4)
    for k in [0:4] do
      Harness.expect
        s!"the tangent graph at {x}: output {k} is {Harness.Exact.floatOfRat values[k]!}, \
          expected {Harness.Exact.floatOfRat expected[k]!} within 1e-12"
        (|values[k]! - expected[k]!| ≤ 1 / 10 ^ 12)
  let box : FlatBox Float := ⟨1, { lo := Tensor.full [1] 0.4375, hi := Tensor.full [1] 0.5625 }⟩
  let direction : FlatBox Float := ⟨1, Box.point (Tensor.full [1] 1)⟩
  let boxes := Op.runIBP D.graph D.payload (Op.inputSeeds D.graph [box, direction])
  for (output, c) in [(0, 0), (1, 1), (3, 2)] do
    let interval ← IO.ofExcept (outputInterval s!"output {output}" D.graph boxes output)
    let lo ← readValue s!"output {output} over [7/16, 9/16]" interval.lo
    let hi ← readValue s!"output {output} over [7/16, 9/16]" interval.hi
    for k in [0:9] do
      let z : ℚ := 7 / 16 + k / 64
      let closed ← readValues s!"the binary128 jet at {z}" (jet wide (z : Wide))
      Harness.expect
        s!"output {output} over [7/16, 9/16]: [{interval.lo}, {interval.hi}] leaves out \
          {Harness.Exact.floatOfRat closed[c]!} at {z}"
        (lo ≤ closed[c]! && closed[c]! ≤ hi)

/-! ## The quotient of the ODE evaluator -/

/-- `t / u` on `t ∈ [1, 2]` and `u ∈ [4, 8]` in `Float` through `ODE.AST.Arith.eval` is exactly
`[1/8 - 2^-56, 1/2 + 2^-53]`. -/
def checkQuotient : IO Unit := do
  let expr ← IO.ofExcept (ODE.Parse.parseExpr "t / u")
  let env : ODE.AST.Env Float := { t := (1, 2), u := (4, 8) }
  let some (lo, hi) := expr.eval (α := Float) ODE.AST.isRhsOp env.get?
    | throw <| IO.userError "t / u on [1, 2] / [4, 8]: no interval"
  let lo' ← readValue "t / u, lower endpoint" lo
  let hi' ← readValue "t / u, upper endpoint" hi
  Harness.expect s!"t / u on [1, 2] / [4, 8] is [{lo}, {hi}], expected [1/8 - 2^-56, 1/2 + 2^-53]"
    (lo' == 1 / 8 - 1 / 2 ^ 56 && hi' == 1 / 2 + 1 / 2 ^ 53)

/-- The three checks of the module doc. -/
def run : IO Unit := do
  checkMLP
  checkTangents
  checkQuotient

end TorchLeanTest.Verification.HostBounds
