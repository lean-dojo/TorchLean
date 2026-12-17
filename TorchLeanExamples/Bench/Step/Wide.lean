/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Bench.Step.Harness
public import TorchLeanExamples.Bench.Step.Synthetic
public import TorchLean.NN.Models.CNN
public import TorchLean.NN.Models.Recurrent
public import TorchLean.NN.Models.ViT
public import TorchLean.NN.Models.CausalTransformer.LanguageModel
public import TorchLean.NN.Models.GCN.Sequential
public import TorchLean.NN.Data.CausalLM
public import TorchLeanExamples.Bench.Classify
public import TorchLeanExamples.Bench.ResNet20
public import TorchLeanExamples.Bench.GAT

/-!
# The seven models of the cross-framework comparison (`bench_wide`)

Each is built with TorchLean's public model API, trained with `Trainer.create` in binary32 on the
maintained CUDA profile, on one fixed minibatch (`Step.Synthetic`, the same SplitMix64
values every framework of the comparison builds; Cora's features for the GCN).

* `mlp`: the 784-256-256-10 ReLU MLP of `bench_mlp` (`Bench.Classify.mlpConfig`) on 128 images of
  `1 × 28 × 28`, cross-entropy against class indices, Adam at `1e-3`.
* `lenet5`: LeNet-5 of `bench_lenet5` (`Bench.Classify.leNet5Config`, tanh, average pooling,
  padding 2) on 128 images of `1 × 28 × 28`, SGD at `0.01` with momentum 0.9.
* `resnet20`: He et al.'s ResNet-20 of `bench_resnet20` (`Bench.ResNet20.model`, batch
  normalization, option-A shortcuts) on 128 images of `3 × 32 × 32`, SGD at `0.1` with momentum
  0.9.
* `gru`: `nn.Recurrent.gru`, one GRU layer of width 128 over 32 steps of 64 features and a linear
  head of 16 logits at every step, cross-entropy against class indices at every step, batch 32,
  Adam at `1e-3`.
* `encoder`: a Transformer encoder, `nn.vit` over a one-dimensional sequence of 128 positions of 32
  features (its patch embedding a convolution of kernel 1, the per-position linear embedding into
  width 256), learned positions, 4 pre-norm blocks of 4 heads of width 64 with tanh-GELU
  feed-forward layers of width 1024, final LayerNorm, the mean over the positions and a linear head
  of 10 logits, batch 32, Adam at `1e-3`.
* `gpt2`: GPT-2 small, `nn.CausalTransformer.indexed` with tied embeddings: vocabulary 50,257,
  12 blocks of 12 heads of width 64, feed-forward width 3,072, tanh GELU, query, key and value
  biases, context 256 (learned positions of that length), next-token cross-entropy, batch 8,
  AdamW at `3e-4` with weight decay 0.01 (torch's defaults).
* `gcn`: Kipf and Welling's two-layer GCN of width 16 on Cora (2,708 nodes, 1,433 row-normalized
  features, 7 classes), `GCN.messagePassing` over the edge list with self-loops and the weights
  `1 / √(d̃ᵢ d̃ⱼ)` (`nn.Graph.gcn`), ReLU between the layers, the mean cross-entropy over the 140
  training nodes (`Bench.GAT.maskedCrossEntropy`), full batch, Adam at `0.01`.

They are timed by `Step.runWorkload` under `Wide.protocol`: five steps that read the loss, fifteen
untimed ones, then `--steps` timed steps (100), stopping early after `--max-seconds` (60) with at
least five. The other flags of `Step.Protocol` override it.
-/

@[expose] public section

open TorchLean TorchLeanExamples

namespace TorchLeanExamples.Bench.Step.Wide

open Synthetic

/-- The protocol of the comparison (see the module docstring). -/
def protocol : Protocol :=
  { lossSteps := 5, warmupSteps := 15, warmupSeconds := 3600, minSteps := 100, maxSteps := 100
    minSeconds := 0, maxSeconds := 60 }

/-- The command's options. -/
structure Options where
  model : String := "mlp"
  dataDir : System.FilePath := "data"
  protocol : Protocol := Wide.protocol
  /-- The runtime flags (`--seed`, `--show-backend`); the device is CUDA. -/
  runtime : Session.Config := {}

/-- The command's name. -/
def exeName : String := "bench_wide"

/-- The models of the comparison. -/
def models : List String := ["mlp", "lenet5", "resnet20", "gru", "encoder", "gpt2", "gcn"]

/-- Parse `--model`, `--data-dir` (the GCN's only), `--steps N` (the timed steps, `--min-steps` and
`--max-steps` both) and the protocol flags. -/
def parse (args : List String) : Except String (Options × List String) := do
  let (model?, args) ← CLI.takeFlagValue? args "model"
  let model := model?.getD "mlp"
  unless models.contains model do
    throw s!"{exeName}: --model must be one of {models}, got {model}"
  -- Only the GCN reads data (Cora); the other models train on synthetic inputs.
  let (dataDir, args) ←
    if model == "gcn" then CLI.takePathFlag args "data-dir" (default := "data")
    else pure ("data", args)
  let (steps, args) ← CLI.takeNatFlag args "steps" (default := Wide.protocol.maxSteps)
  let (protocol, args) ← Protocol.parse exeName
    { Wide.protocol with minSteps := steps, maxSteps := steps } args
  pure ({ model, dataDir, protocol }, args)

/-- `Step.runWorkload` under the options' protocol, with the model's name as the record's first
member after the framework. -/
def time {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (o : Options) (fields : List String) (trainer : TorchLean.Trainer σ τ target indices)
    (data : Data.Dataset σ target.shape target.classes indices) : IO Unit :=
  runWorkload o.protocol o.model (field "model" (Trainer.jsonString o.model) :: fields) trainer data

/-- The backend shared by every model: binary32 on the maintained CUDA profile. -/
def backend : Backend.Selection := .maintained .cuda

/-! ## MLP, LeNet-5, ResNet-20: image classifiers -/

/-- Train a classifier of `classes` logits on `batch` synthetic images of shape `imageShape`. -/
def classifier (o : Options) (batch classes : Nat) (h : 0 < classes)
    {imageShape : Shape}
    (model : nn.Builder (nn.Sequential ([batch] ++ imageShape) [batch, classes]))
    (optimizer : optim.Config) : IO Unit := do
  let input : Tensor Float ([batch] ++ imageShape) := symmetricTensor 1
  time o [field "batch" (toString batch), field "classes" (toString classes),
      field "optimizer" (Trainer.jsonString (reprStr optimizer))]
    (Trainer.create model
      { o.runtime with
        target := .labels [batch] [] classes, objective := .crossEntropy 1,
        optimizer, backend, replay := o.protocol.replay })
    (single (classes := some classes) (indices := none)
      { input, target := labelTensor (s := [batch]) classes h classLabel })

/-- The MLP. -/
def mlp (o : Options) : IO Unit :=
  classifier o 128 10 (by decide) (imageShape := [1, 28, 28])
    (nn.cnn Bench.Classify.mlpConfig [128]) (optim.adam { lr := 1e-3 })

/-- LeNet-5. -/
def lenet5 (o : Options) : IO Unit :=
  classifier o 128 10 (by decide) (imageShape := [1, 28, 28])
    (nn.cnn Bench.Classify.leNet5Config [128]) (optim.sgd { lr := 0.01, momentum := some 0.9 })

/-- ResNet-20. -/
def resnet20 (o : Options) : IO Unit :=
  classifier o 128 10 (by decide) (imageShape := [3, 32, 32])
    (Bench.ResNet20.model 128) (optim.sgd { lr := 0.1, momentum := some 0.9 })

/-! ## GRU -/

/-- One GRU layer of width 128 over 32 steps of 64 features, 16 logits at every step. -/
def gruConfig : nn.Recurrent.Config :=
  { sequenceLength := 32, inputWidth := 64, hiddenWidths := [128], outputWidth := 16 }

/-- The GRU tagger at batch 32. -/
def gru (o : Options) : IO Unit := do
  let config := gruConfig
  let input : Tensor Float (config.inputShape [32]) := symmetricTensor 1
  time o [field "batch" "32", field "seq" "32", field "input" "64", field "hidden" "128",
      field "classes" "16"]
    (Trainer.create (nn.Recurrent.gru config [32])
      { o.runtime with
        target := .labels [32, 32] [] 16, objective := .crossEntropy 2,
        optimizer := optim.adam { lr := 1e-3 }, backend,
        replay := o.protocol.replay })
    (single (classes := some 16) (indices := none)
      { input, target := labelTensor (s := [32, 32]) 16 (by decide) classLabel })

/-! ## Transformer encoder -/

/-- The encoder: 128 positions of 32 features, width 256, 4 blocks of 4 heads, 10 classes. -/
def encoderConfig : nn.ViT.Config 1 :=
  { inChannels := 32
    spatial := [128]
    patchEmbedding := { outChannels := 256, kernel := ![1], stride := ![1] }
    headCount := 4
    headWidth := 64
    feedForwardWidth := 1024
    layerCount := 4
    classCount := 10 }

/-- The encoder at batch 32. -/
def encoder (o : Options) : IO Unit := do
  let config := encoderConfig
  let input : Tensor Float (config.inputShape [32]) := symmetricTensor 1
  time o [field "batch" "32", field "seq" "128", field "features" "32",
      field "width" "256", field "heads" "4", field "depth" "4", field "classes" "10"]
    (Trainer.create (nn.vit config [32])
      { o.runtime with
        target := .labels [32] [] 10, objective := .crossEntropy 1,
        optimizer := optim.adam { lr := 1e-3 }, backend,
        replay := o.protocol.replay })
    (single (classes := some 10) (indices := none)
      { input, target := labelTensor (s := [32]) 10 (by decide) classLabel })

/-! ## GPT-2 small -/

/-- GPT-2 small at context 256. -/
def gpt2Config : nn.CausalTransformer.Config :=
  { sequenceLength := 256
    vocabularySize := 50257
    headCount := 12
    headWidth := 64
    feedForwardWidth := 3072
    layerCount := 12
    attentionInputBias := true }

/-- GPT-2 small at batch 8: the window of 257 tokens of row `b` is entries `257 b, ..., 257 b +
256` of stream 3, modulo the vocabulary; the model reads the first 256 and predicts the last 256. -/
def gpt2 (o : Options) : IO Unit := do
  let config := gpt2Config
  let window : Tensor (Fin 50257) [8, 257] :=
    Tensor.ofFlatFn fun i => ⟨draw 3 i.val % 50257, Nat.mod_lt _ (by decide)⟩
  let sample := Data.CausalLM.tokenSample [8] 256 window
  time o [field "batch" "8", field "seq" "256", field "vocab" "50257", field "width" "768",
      field "heads" "12", field "depth" "12"]
    (Trainer.create (nn.CausalTransformer.indexed config [8] (tieWordEmbeddings := true))
      { o.runtime with
        target := .labels (config.tokenShape [8]) [] config.vocabularySize,
        objective := .crossEntropy 2, optimizer := optim.adamW { lr := 3e-4 },
        backend, replay := o.protocol.replay })
    (.float (pure (Data.SampleStream.mk 1 fun _ => sample)))

/-! ## GCN on Cora -/

open TorchLeanExamples.Bench.GAT (nodes features classes)

/-- Kipf and Welling's two-layer node classifier `Â ReLU(Â X W₀ᵀ + b₀) W₁ᵀ + b₁` on `graph`, as an
`nn.Sequential` of one layer whose state is that of `GCN.layer graph inDim hidDim 0` followed by
that of `GCN.layer graph hidDim outDim 1`: `GCN.sequential` without its mean over the nodes. -/
def gcnNodes {n : Nat} (graph : nn.WeightedGraph n) (inDim hidDim outDim : Nat) :
    nn.Sequential [n, inDim] [n, outDim] :=
  let inputLayer := GCN.layer graph inDim hidDim 0
  let outputLayer := GCN.layer graph hidDim outDim 1
  nn.Sequential.fromLayer
    { kind := s!"GCNNodes({n}, {inDim}, {hidDim}, {outDim})"
      stateShapes := [[graph.graph.count], [hidDim, inDim], [hidDim],
        [graph.graph.count], [outDim, hidDim], [outDim]]
      init := inputLayer.init.append outputLayer.init
      roles := inputLayer.roles.append outputLayer.roles
      validateConfig := do
        inputLayer.validateConfig
        outputLayer.validateConfig
      forward := fun _ {α} _ _ => fun {m} _ _ => fun a₁ w₁ b₁ a₂ w₂ b₂ x =>
        (show m (Ops.Ref (m := m) (α := α) [n, outDim]) from do
          let hidden ← Ops.apply (m := m) (α := α) (.relu (s := [n, hidDim]))
            (← GCN.messagePassing graph.graph a₁ w₁ b₁ x, ())
          GCN.messagePassing graph.graph a₂ w₂ b₂ hidden) }

/-- The GCN on Cora (`Bench.GAT.cora` under `--data-dir`). -/
def gcn (o : Options) : IO Unit := do
  let data ← Bench.GAT.cora o.dataDir
  let graph := nn.Graph.gcn (nn.Graph.ofEdges nodes data.edges)
  let input := data.input
  let target := data.target
  time o [field "nodes" (toString nodes), field "features" (toString features),
      field "hidden" "16", field "classes" (toString classes),
      field "edges" (toString graph.graph.count)]
    (Trainer.create (pure (gcnNodes graph features 16 classes) :
        nn.Builder (nn.Sequential [nodes, features] [nodes, classes]))
      { o.runtime with
        objective := Bench.GAT.maskedCrossEntropy 140,
        optimizer := optim.adam { lr := 0.01 }, backend, replay := o.protocol.replay })
    (single (classes := none) (indices := none) { input, target })

/-- Time the model of `--model` under the runtime flags. -/
def run (runtime : Session.Config) (o : Options) : IO Unit :=
  let o := { o with runtime }
  match o.model with
  | "mlp" => mlp o
  | "lenet5" => lenet5 o
  | "resnet20" => resnet20 o
  | "gru" => gru o
  | "encoder" => encoder o
  | "gpt2" => gpt2 o
  | _ => gcn o

/-- `bench_wide`. It runs on CUDA: `--device` defaults to `cuda` and accepts nothing else. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun _ => s!"{exeName} (device=cuda)") run pure (requirements := { device? := some .cuda })

end TorchLeanExamples.Bench.Step.Wide
