/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional.Spectral
public import TorchLean.NN.Layer.Recurrent
public import TorchLean.Tensor.Layers.Attention
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Sequence

/-!
# Native layers against formulas in binary128

Each check runs a layer in native `Float` on the CPU and compares it with its equations, written
here on arrays and evaluated in binary128 (`Harness.Exact.Wide`) from the same inputs, entry by
entry within `2⁻⁴⁴` relative to `1 + |reference|` (`Harness.Sequence.assertClose`). Every output
is the end of a few dozen correctly rounded or libm operations on values of size one, and `2⁻⁴⁴`
is `512` units of `2⁻⁵³`; the binary128 rounding of the reference is below `2⁻¹⁰⁰`.

- `checkPositions`: the table that `nn.sinusoidalPositionalEncoding` of width 8 from position 3
  stores in its state, against `sin θ` and `cos θ` at `θ = (p + 3) / 10^i` for position `p` and
  feature pair `i`, since `10000^(2i/8) = 10^i`, with `θ` rounded once into binary128.
- `checkAttention`: `Tensor.scaledDotProductAttention` over two batches in the online schedule,
  blocks of two of the five keys with a partial last block, under a mask with a query that allows
  no key and with a multiplier, against `Σ_j w_ij m_ij v_j` over the allowed keys `j`, with
  `w_ij = exp(s_ij) / Σ_l exp(s_il)` over them and `s_ij = Σ_d q_id k_jd / 2`, and zero for a
  query with no allowed key. Then one query over two keys of equal score, multipliers `2` and `0`
  and values `2¹⁰²³` and `0`, in blocks of one key: the weights are `1/2`, so the output is
  `2¹⁰²³` exactly, though the first multiplier times its value overflows.
- `checkSpectral`: `nn.functional.spectralConv` on a grid of six points, width two, with its four
  stored bins, the Nyquist bin among them, and seeded real and imaginary weights `R_k` and `I_k`,
  against the bins `X_k = Σ_n x(n) e^{-2πi nk/6}`, the products `Y_k = X_k (R_k + i I_k)` and
  `y(t) = (1/6) Σ_k m_k (Re Y_k cos θ - Im Y_k sin θ)` at `θ = 2π tk/6`, with multiplicity
  `m_k` one at DC and at the Nyquist bin and two between. The phases are sixths of a turn, whose
  cosines and sines are `0`, `±1/2`, `±1` and `±√3/2`, with `√3` correctly rounded.
  `Harness.Sequence.checkModel` then checks its tape gradients against binary128 and binary128
  central differences.
- `checkLSTM`: `nn.Layer.lstmCell` under `Recurrent.scan` for four steps from a nonzero hidden and
  cell state, the hidden states and the final cell, against the gate equations of
  `TorchLean.LSTM.cell` with `sigmoid z = 1 / (1 + exp(-z))` and `tanh z = 1 - 2 / (exp(2z) + 1)`.
- `checkScan`: `Op.selectiveScan` along six steps with both coefficients shared over the steps,
  from a nonzero state, by `Harness.Sequence.checkModel`: the `Float` forward and tape gradients
  with respect to the coefficients, the input and the initial state against binary128, and the
  binary128 tape against binary128 central differences. The coefficients, at most `0.3`, and the
  input, at most `0.7`, are seeded multiples of `1 / 64` scaled by those bounds and rounded to
  `Float`, so the `Float` scan rounds.

`checkModel` allows `2⁻⁴⁴` for the forward, `2⁻⁴⁰` for the gradients, whose backward chains are
about twice as long, and `2⁻⁴⁰` for the central differences. At the step `h = 2⁻²⁴` a central
difference is off by `h² / 6`, below `2⁻⁵⁰`, times a third derivative along the direction, and by
the binary128 rounding of its two values divided by `h`, below `2⁻⁸⁰`. The spectral convolution is
linear in each tensor. The scan `h t = a h (t - 1) + b x t` is linear in `b`, `x` and the initial
state, and with `|a| ≤ 0.3` its output paired with the cotangent has a third derivative along `a`
below `2⁶`. A wrong tape gradient is off by about the gradient.
-/

@[expose] public section

namespace TorchLeanTest.Models.Layers

open TorchLean TorchLean.Tensor TorchLeanTest.Harness.Sequence Ops
open TorchLeanTest.Harness.Exact (Wide)
open TorchLeanTest.Harness.Model (Exact)
open FloatLib.Numerics (MathFunctions)

/-- The tolerance of a `Float` output against its binary128 reference. -/
def tolerance : Rat := 1 / 2 ^ 44

/-- The exact values `xs` of `Float` entries in binary128, without rounding. -/
def wide (xs : Array (Option Rat)) : Array Wide := xs.map fun q => ((q.getD 0 : Rat) : Wide)

/-- The values of binary128 entries, exactly. -/
def wideValues (xs : Array Wide) : Array (Option Rat) := xs.map Exact.toRat?

/-- `Σ_{i < n} f i`, added in increasing `i` from zero. -/
def total (n : Nat) (f : Nat → Wide) : Wide := (List.range n).foldl (fun acc i => acc + f i) 0

/-! ## Positional encoding -/

/-- `nn.sinusoidalPositionalEncoding` of width 8 from position 3 on two sequences of five
tokens. -/
def sinusoidalModel : nn.Sequential [2, 5, 8] [2, 5, 8] :=
  nn.build 0 (nn.sinusoidalPositionalEncoding [2] (sequenceLength := 5) (embeddingWidth := 8)
    { offset := 3 })

/-- Fail unless the table `sinusoidalModel` stores is within `tolerance` of `sin θ` and `cos θ`
at `θ = (p + 3) / 10^i`. -/
def checkPositions : IO Unit := do
  let expected := (Array.range 40).map fun k =>
    let θ : Wide := (((k / 8 + 3 : Nat) : Rat) / 10 ^ (k % 8 / 2) : Rat)
    if k % 2 = 0 then MathFunctions.sin θ else MathFunctions.cos θ
  let gap ← assertClose "nn.sinusoidalPositionalEncoding: the stored table against binary128"
    (packValues (nn.initialState sinusoidalModel))[0]! (wideValues expected) tolerance
  IO.println s!"  sinusoidal table: passed ({scientific (asFloat gap)})"

/-! ## Online attention -/

/-- Query `i` allows every key `j` but `i + 1`, and query 1 allows none. -/
def allowed (i j : Nat) : Bool := i != 1 && j != i + 1

/-- Fail unless `Tensor.scaledDotProductAttention` in the online schedule over blocks of two keys,
under the mask `allowed` and with a multiplier, is within `tolerance` of its formula, and unless it
gives `2¹⁰²³` exactly where the weights are `1/2`, the multipliers `2` and `0` and the values
`2¹⁰²³` and `0`. -/
def checkAttention : IO Unit := do
  let q := seededTensor [2, 3, 4] 3000
  let k := seededTensor [2, 5, 4] 3001
  let v := seededTensor [2, 5, 3] 3002
  let multiplier := seededTensor [2, 3, 5] 3003
  let mask : Tensor Bool [3, 5] := Tensor.stackLeading fun i =>
    Tensor.stackLeading fun j => Tensor.scalar (allowed i.val j.val)
  let output := Tensor.scaledDotProductAttention (batch := [2]) (rows := 3) (keys := 5)
    (depth := 4) (width := 3) q k v 0.5 (some mask) (some multiplier) (.online { size := 2 })
  let (qs, ks, vs, ms) := (wide (values q), wide (values k), wide (values v),
    wide (values multiplier))
  let expected := (Array.range 18).map fun idx =>
    let (b, i, c) := (idx / 9, idx % 9 / 3, idx % 3)
    let kept := (List.range 5).filter (allowed i)
    let weight (j : Nat) : Wide :=
      MathFunctions.exp (total 4 (fun d => qs[b * 12 + i * 4 + d]! * ks[b * 20 + j * 4 + d]!) / 2)
    let normalizer := kept.foldl (fun acc j => acc + weight j) 0
    kept.foldl (init := 0) fun acc j =>
      acc + weight j / normalizer * ms[b * 15 + i * 5 + j]! * vs[b * 15 + j * 3 + c]!
  let gap ← assertClose "Tensor.scaledDotProductAttention (online, masked, weighted) against \
    binary128" (values output) (wideValues expected) tolerance
  let top : Float := 2 ^ 1023
  let overflow := Tensor.scaledDotProductAttention (batch := []) (rows := 1) (keys := 2)
    (depth := 1) (width := 1) (Tensor.full _ 0) (Tensor.full _ 0)
    ([[top], [0]] : Tensor Float [2, 1]) 1 none (some ([[2, 0]] : Tensor Float [1, 2]))
    (.online { size := 1 })
  discard <| assertClose "Tensor.scaledDotProductAttention (online) where a multiplier times its \
    value overflows" (values overflow) #[some (2 ^ 1023)] 0
  IO.println s!"  online attention: passed ({scientific (asFloat gap)})"

/-! ## Spectral convolution -/

/-- `nn.functional.spectralConv` on a grid of six points, width two and the four stored bins, as a
model whose state is the real and the imaginary weights `[4, 2, 2]`. -/
def spectralModel : nn.Sequential [6, 2] [6, 2] :=
  programLayer "SpectralConv(6, 2, 4)" [[4, 2, 2], [4, 2, 2]] (seededPack 0.5 1200 _)
    fun ps x => match ps with
      | .cons real (.cons imag .nil) =>
          nn.functional.spectralConv (by decide) (by decide) (by decide) x real imag

/-- Fail unless `spectralModel` is within `tolerance` of its formula and passes
`Harness.Sequence.checkModel`. -/
def checkSpectral : IO Unit := do
  let state := seededPack 0.5 1200 spectralModel.stateShapes
  let x := seededTensor [6, 2] 1210
  let (real, imag) := match state with
    | .cons real (.cons imag .nil) => (wide (values real), wide (values imag))
  let xs := wide (values x)
  let half3 : Wide := MathFunctions.sqrt 3 / 2
  let cos (r : Nat) : Wide := ((#[1, 1 / 2, -1 / 2, -1, -1 / 2, 1 / 2] : Array Rat)[r % 6]! : Rat)
  let sin (r : Nat) : Wide := ((#[0, 1, 1, 0, -1, -1] : Array Rat)[r % 6]! : Rat) * half3
  let xRe (k i : Nat) := total 6 fun n => xs[n * 2 + i]! * cos (n * k)
  let xIm (k i : Nat) := -(total 6 fun n => xs[n * 2 + i]! * sin (n * k))
  let yRe (k o : Nat) := total 2 fun i =>
    xRe k i * real[(k * 2 + i) * 2 + o]! - xIm k i * imag[(k * 2 + i) * 2 + o]!
  let yIm (k o : Nat) := total 2 fun i =>
    xRe k i * imag[(k * 2 + i) * 2 + o]! + xIm k i * real[(k * 2 + i) * 2 + o]!
  let expected := (Array.range 12).map fun idx =>
    let (t, o) := (idx / 2, idx % 2)
    total 4 (fun k => (if k == 0 || k == 3 then 1 else 2) *
      (yRe k o * cos (t * k) - yIm k o * sin (t * k))) / 6
  let gap ← assertClose "nn.functional.spectralConv against binary128"
    (values (evaluate spectralModel state x)) (wideValues expected) tolerance
  let report ← checkModel (β := Wide) "nn.functional.spectralConv" spectralModel state x
    (seededTensor [6, 2] 1220) tolerance (1 / 2 ^ 40) (1 / 2 ^ 40)
  IO.println s!"  spectral convolution: passed ({scientific (asFloat gap)}; {report.describe})"

/-! ## LSTM -/

/-- The parameters of an LSTM cell from two inputs to two hidden units, then the initial hidden
and cell states. -/
abbrev lstmShapes : List Shape := nn.Layer.lstmCellShapes 2 2 ++ [[2], [2]]

/-- `nn.Layer.lstmCell` under `Recurrent.scan` over four steps from the initial state of its
state: the four hidden states, then the final cell. -/
def lstmModel : nn.Sequential [4, 2] [5, 2] :=
  programLayer "LSTM from a nonzero state" lstmShapes (seededPack 0.5 1100 _) fun ps xs =>
    match ps with
    | .cons wF (.cons bF (.cons wI (.cons bI (.cons wC (.cons bC (.cons wO (.cons bO
        (.cons initialHidden (.cons initialCell .nil))))))))) => do
        let (hiddens, (_, final)) ← Recurrent.scan (fun x state => do
          let next ← nn.Layer.lstmCell (lead := [])
            (.cons wF (.cons bF (.cons wI (.cons bI (.cons wC (.cons bC (.cons wO
              (.cons bO .nil)))))))) x state
          pure (next, next.1)) (initialHidden, initialCell) xs
        let finalRow ← Ops.apply (.reshape (s := [2]) (t := [1, 2]) (by decide)) (final, ())
        Ops.apply (.cat (s := .dim 0 [2]) ⟨0, by simp⟩ [4, 1]) (hiddens, finalRow, ())

/-- Fail unless `lstmModel` is within `tolerance` of the gate equations. -/
def checkLSTM : IO Unit := do
  let state := seededPack 0.5 1100 lstmShapes
  let x := seededTensor [4, 2] 1110
  let p := (packValues state).map wide
  let xs := wide (values x)
  let sigmoid (z : Wide) : Wide := 1 / (1 + MathFunctions.exp (-z))
  let tanh (z : Wide) : Wide := 1 - 2 / (MathFunctions.exp (2 * z) + 1)
  -- Gate `g` (forget, input, candidate, output) at unit `r` on `[x; h]`.
  let gate (g : Nat) (input : Array Wide) (r : Nat) : Wide :=
    let (weight, bias) := (p[2 * g]!, p[2 * g + 1]!)
    bias[r]! + total 4 fun c => weight[r * 4 + c]! * input[c]!
  let (outputs, _, cell) := (List.range 4).foldl (fun (outputs, h, c) t =>
    let input := #[xs[2 * t]!, xs[2 * t + 1]!, h[0]!, h[1]!]
    let c := (Array.range 2).map fun r =>
      sigmoid (gate 0 input r) * c[r]! + sigmoid (gate 1 input r) * tanh (gate 2 input r)
    let h := (Array.range 2).map fun r => sigmoid (gate 3 input r) * tanh c[r]!
    (outputs ++ h, h, c)) (#[], p[8]!, p[9]!)
  let gap ← assertClose "nn.Layer.lstmCell from a nonzero state against binary128"
    (values (evaluate lstmModel state x)) (wideValues (outputs ++ cell)) tolerance
  IO.println s!"  LSTM from a nonzero state: passed ({scientific (asFloat gap)})"

/-! ## Selective scan -/

/-- `Op.selectiveScan` along six steps of width two with both coefficients shared over the steps,
from the initial state of its state: the coefficients, then the initial state. -/
def scanModel : nn.Sequential [6, 2] [6, 2] :=
  programLayer "selective scan" [[2], [2], [2]] (seededPack 0.3 1300 _) fun ps x =>
    match ps with
    | .cons a (.cons b (.cons initial .nil)) =>
        Ops.apply (.selectiveScan (s := [6, 2]) ⟨0, by decide⟩ true true) (a, b, x, initial, ())

/-- Fail unless `scanModel` passes `Harness.Sequence.checkModel`. -/
def checkScan : IO Unit := do
  let report ← checkModel (β := Wide) "Op.selectiveScan" scanModel
    (seededPack 0.3 1300 scanModel.stateShapes) (seededTensor [6, 2] 1310 0.7)
    (seededTensor [6, 2] 1320) tolerance (1 / 2 ^ 40) (1 / 2 ^ 40)
  IO.println s!"  shared-coefficient selective scan: passed ({report.describe})"

/-- Every check. -/
def run : IO Unit := do
  checkPositions
  checkAttention
  checkSpectral
  checkLSTM
  checkScan

end TorchLeanTest.Models.Layers
