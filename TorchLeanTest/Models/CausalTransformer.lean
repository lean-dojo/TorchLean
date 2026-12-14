/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.CausalTransformer.LanguageModel
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Model
public import TorchLeanTest.Harness.Sequence

/-!
# The tied token table of the causal language model

`nn.CausalTransformer.indexed` with `tieWordEmbeddings := true` looks the tokens up in its table `E`
and computes the logits as `h Eᵀ`, so the gradient of a loss for `E` is the sum of its gradients
through the lookup and through the head. `run` takes the model of one block, three positions, a
vocabulary of five, two heads of width two and a feed-forward width of six from the seed 21, with
the next-token cross entropy against the labels (`Trainer.objectiveDef`) on the tokens `3, 1, 3` and
the targets `1, 3, 0`. The untied model from the same seed has the same table and body, and with its
head weight set to `E` and its head bias to zero it computes the logits of the tied one.

The table gradient of the tied model on the CPU tape in native `Float` must be within
`2^-40 (1 + max |g|)` of `g`, the sum of the untied model's gradients for its table and for its
head weight on the binary128 tape. Each of the two terms has an entry above twice that tolerance
(the largest are `0.302` and `0.310`), so a gradient that misses either use fails, and the
observed error is `6.2e-17` of that scale.
-/

@[expose] public section

namespace TorchLeanTest.Models.CausalTransformer

open TorchLean
open TorchLeanTest.Harness (expect)
open TorchLeanTest.Harness.Exact
open TorchLeanTest.Harness.Model
open TorchLeanTest.Harness.Sequence (scientific)

/-- One block, three positions, five tokens, two heads of width two and a feed-forward width of
six, with the other defaults of `nn.CausalTransformer.Config`. -/
def config : nn.CausalTransformer.Config :=
  { sequenceLength := 3, vocabularySize := 5, headCount := 2, headWidth := 2,
    feedForwardWidth := 6, layerCount := 1 }

/-- The model of `config` with the token table as its head, from the seed 21. -/
def run.tied := nn.build 21 (nn.CausalTransformer.indexed config (tieWordEmbeddings := true))

/-- The model of `config` with its own head, from the seed 21. -/
def run.untied := nn.build 21 (nn.CausalTransformer.indexed config)

/-- The tokens `3, 1, 3` and the targets `1, 3, 0`. -/
def run.gradient.data : TensorPack (Fin 5) [[3], [3]] :=
  .cons (Tensor.ofFlatFn fun i => #[3, 1, 3][i.val]!)
    (.cons (Tensor.ofFlatFn fun i => #[1, 3, 0][i.val]!) .nil)

/-- The entries of each tensor of a pack. -/
def tensors {α : Type} [Storage α] : {ss : List Shape} → TensorPack α ss → Array (Array α)
  | [], .nil => #[]
  | _ :: _, .cons t rest => #[t.toArray] ++ tensors rest

/-- The gradient of the next-token cross entropy for each state tensor of `model` at `state`,
on the CPU tape in `α`. -/
def run.gradient {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (model : nn.IndexedModel (config.tokenShape []) (config.vocabularyShape [])
      (Fin config.vocabularySize))
    (state : TensorPack α model.stateShapes) : IO (Array (Array α)) := do
  let module ← nn.ObjectiveModule.create (α := α) (β := Fin 5) (stateShapes := model.stateShapes)
    (inputShapes := []) (dataInputShapes := [[3], [3]])
    (loss := (Trainer.objectiveDef
      (target := .labels (config.tokenShape []) [] config.vocabularySize)
      (indices := some config.vocabularySize) model (.crossEntropy 1) inferInstance).loss)
    (initState := state)
  pure (tensors (← module.grad .nil gradient.data))

/-- The check of the module docstring. -/
def run : IO Unit := do
  let tiedState := run.tied.toStateSpec.initState
  let parts := tensors tiedState
  let n := parts.size
  expect s!"tied causal model: state shapes {run.tied.stateShapes} and {run.untied.stateShapes}"
    (run.untied.stateShapes == run.tied.stateShapes ++ [[5, 4], [5]])
  let untiedState : TensorPack Float run.untied.stateShapes :=
    Harness.Gradient.packOfFn (fun t k => if t < n then (parts[t]!)[k]! else
      if t == n then (parts[0]!)[k]! else 0) _
  let native ← readValues "tied table gradient in Float" (← run.gradient run.tied tiedState)[0]!
  let wide ← run.gradient run.untied (packToWide untiedState)
  let lookup ← readValues "untied table gradient in binary128" wide[0]!
  let head ← readValues "untied head weight gradient in binary128" wide[n]!
  let reference := (lookup.zip head).map fun (a, b) => a + b
  let scale : ℚ := 1 + reference.foldl (fun m q => max m |q|) 0
  let tolerance : ℚ := scale / 2 ^ 40
  let largest (xs : Array ℚ) : ℚ := xs.foldl (fun m q => max m |q|) 0
  expect s!"tied causal model: the lookup term {floatOfRat (largest lookup)} or the head term \
    {floatOfRat (largest head)} is within twice the tolerance {floatOfRat tolerance}"
    (largest lookup > 2 * tolerance && largest head > 2 * tolerance)
  let error : ℚ := (native.zip reference).foldl (fun m (a, b) => max m |a - b|) 0
  expect s!"tied causal model: {native.size} table gradient entries in Float, \
    {reference.size} in binary128" (native.size == 20 && reference.size == 20)
  expect s!"tied causal model: the Float table gradient is {floatOfRat error} from the binary128 \
    sum, above {floatOfRat tolerance}" (error ≤ tolerance)
  IO.println s!"  tied causal model: Float table gradient within \
    {scientific (floatOfRat (error / scale))} (1 + max |g|) of the binary128 sum of the lookup \
    and head gradients, largest lookup term {scientific (floatOfRat (largest lookup))} and head \
    term {scientific (floatOfRat (largest head))}"

end TorchLeanTest.Models.CausalTransformer
