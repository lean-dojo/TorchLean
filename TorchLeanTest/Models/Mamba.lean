/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Mamba
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Sequence

/-!
# Mamba against its recurrence

`nn.mamba` runs the selective recurrence `Mamba.step` over a sequence. Its reference is
`run.checkLayer.specMamba`, the recurrence written here on arrays from the docstrings of
`Mamba.Parameters` and `Mamba.step`: the projections `[out, in]`, the causal depthwise convolution
over the newest-first history of projected tokens, `u = SiLU(conv)`,
`Δ = softplus(dtProj u + dtBias)`, `h ← exp(-Δ exp(logA)) ⊙ h + Δ (bProj u) u`, the readout
`h (cProj u) + dSkip u` gated by `SiLU(zProj x)`, and `outProj`, with `SiLU z = z / (1 + exp(-z))`
and `softplus z = log(1 + exp z)` rather than the library's guarded forms. At four tokens, two
features, one expanded channel per feature, two states and two taps, at seeded parameters, every
entry of the layer under the pure interpreter must be within `2⁻¹⁰⁰ (1 + |y|)` of the recurrence's
`y` in binary128, and in native `Float` within `2⁻⁴⁴ (1 + |y|)` of the binary128 `y`. The entries
are at most `2.2e-3`, and the observed gaps are `3.8e-37` and `6.3e-19`. Swapping the taps or
dropping the decay, the carried state, its readout, the skip or either bias moves some entry by at
least `7e-6`, so the check detects each.

A one-layer `nn.Mamba.languageModel` of width four, a model of token ids whose embedding reads them
as indices, then learns to predict the first token of sixteen binary sequences at every position
(`Harness.Sequence.learn`). The convolution sees two tokens, so
the last two positions can obtain the first token only from the state. It must end below half its
initial loss and below `0.1`, with every position correct, and the first `cudaSteps` steps on CUDA
must end within `Harness.Sequence.cudaTolerance` of the CPU's in the loss, the outputs and the
parameters. The run goes from `0.675`, near `log 2`, to `8.1e-7`, and the CUDA steps end within
`5.9e-15` of the CPU's.
-/

@[expose] public section

namespace TorchLeanTest.Models.Mamba

open TorchLean TorchLean.Tensor TorchLeanTest.Harness.Sequence
open TorchLeanTest.Harness.Exact (Wide toWide packToWide)
open TorchLeanTest.Harness.Model (Exact)
open FloatLib.Numerics (MathFunctions)

/-! ## The recurrence on arrays -/

/-- The row-major `rows × cols` matrix `w` times the vector `v` of `cols` entries. -/
def run.checkLayer.specMamba.matvec {β : Type} [Add β] [Mul β] [Zero β] [Inhabited β]
    (w v : Array β) (rows cols : Nat) : Array β :=
  (Array.range rows).map fun j =>
    (List.range cols).foldl (init := 0) fun acc i => acc + w[j * cols + i]! * v[i]!

/-- The entries of each tensor of a pack, row-major, tensor after tensor. -/
def run.checkLayer.packEntries {β : Type} [Storage β] :
    {ss : List Shape} → TensorPack β ss → Array (Array β)
  | [], .nil => #[]
  | _ :: _, .cons t rest => #[t.toArray] ++ packEntries rest

/-- The rows of a `[steps, width]` tensor. -/
def run.checkLayer.rowsOf {β : Type} [Storage β] {steps width : Nat} (x : Tensor β [steps, width]) :
    Array (Array β) :=
  (Array.range steps).map fun t => x.toArray.extract (t * width) ((t + 1) * width)

variable {β : Type} [Storage β] [Context β]

/-- The Mamba recurrence from a zero state and an empty history on the rows `xs` of `inputWidth`
features, with the eleven tensors `p` of `Mamba.Parameters` in the layer's state order,
`innerWidth` channels, `stateWidth` states, `kernelWidth` taps and `outputWidth` outputs. -/
def run.checkLayer.specMamba (p : Array (Array β))
    (inputWidth innerWidth stateWidth outputWidth kernelWidth : Nat) (xs : Array (Array β)) :
    Array (Array β) := Id.run do
  let sigmoid (z : β) : β := 1 / (1 + MathFunctions.exp (-z))
  let silu (z : β) : β := z * sigmoid z
  let softplus (z : β) : β := MathFunctions.log (1 + MathFunctions.exp z)
  let zeros : Array β := Array.replicate innerWidth 0
  let mut hidden : Array β := Array.replicate (innerWidth * stateWidth) 0
  let mut history : Array (Array β) := #[]
  let mut outputs : Array (Array β) := #[]
  for x in xs do
    let content := specMamba.matvec p[0]! x innerWidth inputWidth
    let gate := specMamba.matvec p[1]! x innerWidth inputWidth
    history := (#[content] ++ history).take kernelWidth
    let convolution := (Array.range innerWidth).map fun d =>
      (List.range kernelWidth).foldl (init := (p[3]!)[d]!) fun acc tap =>
        acc + (p[2]!)[tap * innerWidth + d]! * (history.getD tap zeros)[d]!
    let u := convolution.map silu
    let delta :=
      ((specMamba.matvec p[4]! u innerWidth innerWidth).zipWith (· + ·) p[5]!).map softplus
    let b := specMamba.matvec p[7]! u stateWidth innerWidth
    let c := specMamba.matvec p[8]! u stateWidth innerWidth
    hidden := (Array.range (innerWidth * stateWidth)).map fun i =>
      let d := i / stateWidth
      let n := i % stateWidth
      MathFunctions.exp (-(delta[d]! * MathFunctions.exp (p[6]!)[i]!)) * hidden[i]! +
        delta[d]! * b[n]! * u[d]!
    let y := (Array.range innerWidth).map fun d =>
      (List.range stateWidth).foldl (init := (p[9]!)[d]! * u[d]!) fun acc n =>
        acc + hidden[d * stateWidth + n]! * c[n]!
    outputs := outputs.push
      (specMamba.matvec p[10]! (y.zipWith (· * ·) (gate.map silu)) outputWidth innerWidth)
  return outputs

/-! ## The layer against the recurrence -/

/-- One expanded channel per feature, two states and two taps. -/
def run.checkLayer.layer.options : TorchLean.Mamba.Options :=
  { expansion := 1, stateWidth := 2, kernelWidth := 2 }

/-- The Mamba layer from two features to two on four tokens. -/
def run.checkLayer.layer : nn.Sequential [4, 2] [4, 2] :=
  nn.build 31 (nn.mamba 4 2 2 (options := layer.options))

/-- The check of the module docstring at the seeded input `seededTensor [4, 2] 1040` and the
seeded parameters `seededPack 0.5 1041`, in `[-1/2, 1/2]`. -/
def run.checkLayer : IO Unit := do
  let x := seededTensor [4, 2] 1040
  let state := seededPack 0.5 1041 checkLayer.layer.stateShapes
  let wideState := packToWide state
  let expected :=
    (checkLayer.specMamba (checkLayer.packEntries wideState) 2 2 2 2 2
      (checkLayer.rowsOf (toWide x))).flatMap fun row => row.map Exact.toRat?
  let wide ← assertClose "nn.mamba in binary128 against specMamba"
    (values (evaluate checkLayer.layer wideState (toWide x))) expected (1 / 2 ^ 100)
  let native ← assertClose "nn.mamba in Float against the binary128 specMamba"
    (values (evaluate checkLayer.layer state x)) expected (1 / 2 ^ 44)
  IO.println s!"  nn.mamba against specMamba: binary128 within {scientific (asFloat wide)}, \
    Float within {scientific (asFloat native)}"

/-! ## Learning past the convolution -/

/-- A one-layer language model of two tokens and width four on four positions, with the layer's
options, over token ids. -/
def run.languageModel : nn.IndexedModel [4] [4, 2] (Fin 2) :=
  nn.build 35 (nn.Mamba.languageModel
    { vocabularySize := 2, modelWidths := [4], expansion := 1, stateWidth := 2,
      kernelWidth := 2 } 4)

/-- The rows of one-hot vectors of width two of `tokens`. -/
def run.firstTokenSamples.oneHotRows (tokens : Array Nat) : Tensor Float [4, 2] :=
  Tensor.ofFlatFn fun i => if tokens[i.val / 2]! == i.val % 2 then 1 else 0

/-- The first-token task: every binary sequence of four tokens, as token ids, and at every position
the first token, one-hot. -/
def run.firstTokenSamples : Array (Sample.Supervised (Fin 2) [4] [4, 2] Float) :=
  (Array.range 16).map fun n =>
    let tokens := (Array.range 4).map fun t => (n >>> t) % 2
    { input := Tensor.ofFlatFn fun i => ⟨tokens[i.val]! % 2, Nat.mod_lt _ (by decide)⟩
      target := firstTokenSamples.oneHotRows (Array.replicate 4 tokens[0]!) }

/-- The checks of the module docstring, and the comparison of the training on CUDA, for the CUDA
suite to run. -/
def run : IO (List (IO Unit)) := do
  run.checkLayer
  pure [← learn (indices := some 2) "nn.Mamba.languageModel on the first-token task"
    run.languageModel (.crossEntropy 1)
    run.firstTokenSamples 0.1 (classes := 2)]

end TorchLeanTest.Models.Mamba
