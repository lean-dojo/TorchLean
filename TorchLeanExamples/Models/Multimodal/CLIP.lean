/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean clip
-/

module

public import TorchLean.NN.Models.CLIP
public import TorchLean.NN.CLI.Trainer
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train

/-!
# CLIP on paired synthetic views

`torchlean clip` trains `nn.clip` with `Loss.clip` on pairs of two views of one hidden
concept, standing in for an image and its caption. Concept `k` is a standard normal vector of 4
entries; its "image" is a fixed random linear map of it onto 8 features and its "text" another
onto 6, each with a normal noise of standard deviation `0.1`. Both towers are MLPs onto a shared
16-dimensional embedding. The run trains on 8 batches of 16 pairs with Adam and prints the
contrastive loss before and after and how many of the 16 images of a held-out batch score their
own text highest.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Multimodal.CLIP
open TorchLean

/-- Pairs per batch. -/
abbrev pairs : Nat := 16

/-- Image features. -/
abbrev imageFeatures : Nat := 8

/-- Text features. -/
abbrev textFeatures : Nat := 6

/-- Entries of a hidden concept. -/
abbrev concepts : Nat := 4

/-- Training batches. -/
abbrev batches : Nat := 8

/-- Entry `d` of concept `k`. -/
def concept (k d : Nat) : Float := Random.normalScalar 31 (concepts * k + d)

/-- Feature `i` of view `key` of concept `k`: row `i` of the fixed map of `key` applied to the
concept, plus noise. -/
def view (key : UInt64) (features k i : Nat) : Float :=
  (List.range concepts).foldl
      (fun total d => total + Random.normalScalar key (concepts * i + d) * concept k d) 0 /
    Float.sqrt (Float.ofNat concepts) +
    0.1 * Random.normalScalar (key + 1) (features * k + i)

/-- Batch `b`: row `r` holds the image of concept `pairs * b + r`, then its text. -/
def batch (b : Nat) : Tensor Float [pairs, imageFeatures + textFeatures] :=
  Tensor.ofCoordFn fun (⟨r, _⟩, ⟨f, _⟩, _) =>
    let k := pairs * b + r
    if f < imageFeatures then view 41 imageFeatures k f
    else view 53 textFeatures k (f - imageFeatures)

/-- The training batches, against no target (`Loss.clip` takes the matching pairs from the
batch order). -/
def samples :
    Array (autograd.Model.Target.Sample Float [pairs, imageFeatures + textFeatures] .none) :=
  (Array.range batches).map fun b => { input := batch b, target := Tensor.scalar 0 }

/-- The model: two MLPs with one hidden layer of 32 onto 16 dimensions. -/
def model : nn.Builder (nn.Sequential [pairs, imageFeatures + textFeatures] [pairs, pairs]) := do
  let image ← nn.mlp imageFeatures 16 { hiddenWidths := [32] } (batchShape := [pairs])
  let text ← nn.mlp textFeatures 16 { hiddenWidths := [32] } (batchShape := [pairs])
  pure (nn.clip image text)

/-- `Loss.clip` as the trainer objective, against no target. -/
def objective : autograd.Model.Loss [pairs, pairs] .none :=
  .custom "clip contrastive loss" fun {_} _ _ => fun {_} _ _ => fun logits => Loss.clip logits

/-- Default run settings: Adam at rate `0.005`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.005 } }

/-- The trainer of `model` under `Loss.clip`. -/
def trainer (runtime : Trainer.RunConfig) :
    TorchLean.Trainer [pairs, imageFeatures + textFeatures] [pairs, pairs] .none :=
  Trainer.create model { runtime with target := .none, objective }

/-- The images whose own text scores highest in `logits`. -/
def matched (logits : Tensor Float [pairs, pairs]) : Nat :=
  (List.finRange pairs).countP fun i =>
    (List.finRange pairs).all fun j => j == i || Tensor.get2 logits i j < Tensor.get2 logits i i

/-- Train for 100 steps, then print the losses and the held-out matches. -/
def main (args : List String) : IO Unit := do
  let runtime ← Trainer.RunConfig.parseCommandLine "clip" args runConfig
  let session ← (trainer runtime).open
  let (before, after) ← session.fullBatch samples 100
  let logits ← session.predict (batch batches)
  IO.println s!"clip (device={runtime.device.cliName}): {batches} batches of {pairs} pairs, \
    100 steps, contrastive loss {before} -> {after}, {matched logits} of {pairs} held-out images \
    score their own text highest"

end TorchLeanExamples.Models.Multimodal.CLIP
