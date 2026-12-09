/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Models.Graph.GAT
public import TorchLeanExamples.Models.Multimodal.CLIP
public import TorchLeanExamples.Models.Sequence.Word2Vec
public import TorchLeanTest.Harness

/-!
# Training checks of GAT, word2vec and CLIP

Three models of `TorchLeanExamples/Models` train for a fixed number of full-batch steps from their
fixed seeds, with their gradients from the autograd tape, and the final evaluation-mode mean loss
must fall below a stated threshold. `checks device` are the trainings on `device`.

| model | steps | threshold |
| --- | --- | --- |
| GAT (`nn.gat`, CPU: Zachary's karate club, two labeled members, Adam `0.01`) | 30 | `0.1` |
| word2vec (`nn.skipGram`, CPU: 1024 pairs on a ring of 16 words, Adam `0.05`) | 50 | `0.4` |
| CLIP (`nn.clip`, CUDA: 8 batches of 16 pairs, MLP towers, Adam `0.005`) | 100 | `0.25` |

The GAT check runs on the CPU, where it takes two minutes on the interpreter. word2vec trains in
binary32 through `nn.ObjectiveModule` (`Word2Vec.fit`) on the negative-sampling loss, which is
`log 2 ≈ 0.693` while its context table keeps its initial zeros. CLIP's loss is the symmetric
contrastive loss `Loss.clip`.
-/

@[expose] public section

namespace TorchLeanTest.Models.Learning
open TorchLean
open TorchLeanExamples.Models

/-- Fail unless the loss `after` of `steps` steps on `device` is finite, below the loss `before`
them and below `threshold`, under `name`. -/
def expectLower (name : String) (device : Backend.Device) (steps : Nat) (threshold : Float)
    (before after : Float) : IO Unit := do
  unless after.isFinite && after < before && after < threshold do
    throw <| IO.userError
      s!"{name} ({device.cliName}): loss {before} -> {after} after {steps} steps, \
        expected below {threshold}"
  IO.println s!"  {name} ({device.cliName}): loss {before} -> {after}"

/-- Fit `create` on `samples` for `steps` steps on `device` and require the final mean loss to be
finite, below the initial one and below `threshold`, under `name`; with `trainingLoss` the losses
are the training-mode ones of the first and last step. -/
def expectFit {σ τ : Shape} (name : String) (device : Backend.Device) (base : Trainer.RunConfig)
    (create : Trainer.RunConfig → TorchLean.Trainer σ τ)
    (samples : Array (Sample.Supervised Float σ τ)) (steps : Nat) (threshold : Float)
    (trainingLoss : Bool := false) : Harness.Check :=
  (if device matches .cpu then Harness.Check.host else Harness.Check.onCUDA) name do
    let session ← (create { base with backend := .maintained device }).open
    let (before, after) ← session.fullBatch samples steps trainingLoss
    expectLower name device steps threshold before after

/-- Every training check on `device`, under its name. -/
def checks (device : Backend.Device := .cpu) : List Harness.Check :=
  match device with
  | .cpu =>
    [ expectFit "GAT" device Graph.GAT.runConfig Graph.GAT.trainer Graph.GAT.samples 30 0.1
    , .host "word2vec" do
        let (before, after, _) ← Sequence.Word2Vec.fit Sequence.Word2Vec.runConfig 50
        expectLower "word2vec" device 50 0.4 before after ]
  | _ =>
    [ expectFit "CLIP" device Multimodal.CLIP.runConfig Multimodal.CLIP.trainer
        Multimodal.CLIP.samples 100 0.25 ]

end TorchLeanTest.Models.Learning
