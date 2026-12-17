/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Bench.Step.Harness
public import TorchLeanExamples.Bench.Step.Synthetic
public import TorchLean.NN.Models.CNN
public import TorchLean.NN.Models.CausalTransformer
public import TorchLean.NN.Models.Recurrent
public import TorchLean.NN.Models.ViT
public import TorchLean.NN.CLI.Training.Command

/-!
# The five architectures of the step-time table (`bench_step`)

Each is built with TorchLean's public model API and trained with `Trainer.create` on plain SGD
(`--lr`), binary32, on the maintained CUDA profile, and timed by `Step.runWorkload` under the
protocol flags of `Step.Protocol`. Every model owns its batch axis, so the
dataset is one sample holding the whole batch, and one training step is one `Samples.step` on it.

* `mlp`: `nn.Sequential` of `nn.linear` and ReLU, `--input → --width → --width → 1`, mean squared
  error against a target in `[0, 1)`.
* `cnn`: `nn.cnn`, one stage per entry of `--channels` (a 3 × 3 convolution with padding 1, ReLU,
  2 × 2 max pooling with stride 2) on `3 × --image × --image` images and a linear head of
  `--classes` logits, cross-entropy against class indices.
* `transformer`: `nn.CausalTransformer.oneHot`, the GPT-2 layout (one-hot token embedding, learned
  positions, `--depth` pre-norm blocks of `--heads` causal heads with width `--width`, feed-forward
  width `4 * --width`, tanh GELU, final LayerNorm, linear vocabulary head), next-token
  cross-entropy against class indices over `--seq` positions and `--vocab` tokens.
* `vit`: `nn.vit`, a vision Transformer on `3 × --image × --image` images: patches of
  `--patch × --patch` embedded by a convolution with that kernel and stride into `--width`
  channels, learned positions, `--depth` pre-norm blocks as above without the mask, a final
  LayerNorm, the mean of the tokens (`ViT.Pooling.mean`) and a linear head of `--classes` logits,
  cross-entropy against class indices.
* `gru`: `nn.Recurrent.gru`, one GRU layer of width `--hidden` in PyTorch's reset-after convention
  over `--seq` steps of `--input` features, and a linear head of `--classes` logits at every step,
  cross-entropy against class indices.

The classifiers' cross-entropy reads class indices (`Target.labels`); with `--targets onehot` it
reads their one-hot rows as class weights (`Target.value`), the same loss.
-/

@[expose] public section

open TorchLean
open scoped TorchLean.nn.Sequential

namespace TorchLeanExamples.Bench.Step.Speed

open Synthetic

/-- The command's options. -/
structure Options where
  arch : String := "mlp"
  batch : Nat := 128
  width : Nat := 256
  depth : Nat := 2
  input : Nat := 256
  channels : List Nat := [16, 32]
  image : Nat := 32
  patch : Nat := 4
  seq : Nat := 64
  heads : Nat := 4
  vocab : Nat := 256
  hidden : Nat := 64
  classes : Nat := 10
  lr : Float := 0.01
  /-- `labels`: the classifiers' cross-entropy reads class indices; `onehot`: it reads their
  one-hot rows as class weights, the same loss through `Target.value`. -/
  targets : String := "labels"
  /-- The timing protocol. -/
  protocol : Protocol := {}
  /-- The runtime flags (`--seed`, `--show-backend`); the device is CUDA. -/
  runtime : Session.Config := {}

/-- The command's name. -/
def exeName : String := "bench_step"

/-- Parse the architecture, shape and protocol flags. -/
def parse (args : List String) : Except String (Options × List String) := do
  let d : Options := {}
  let (arch?, args) ← CLI.takeFlagValue? args "arch"
  let arch := arch?.getD d.arch
  unless ["mlp", "cnn", "transformer", "vit", "gru"].contains arch do
    throw s!"{exeName}: --arch must be mlp, cnn, transformer, vit or gru, got {arch}"
  let (batch, args) ← CLI.takePositiveNatFlag args exeName "batch" (default := d.batch)
  let (width, args) ← CLI.takePositiveNatFlag args exeName "width" (default := d.width)
  let (depth, args) ← CLI.takeNatFlag args "depth" (default := d.depth)
  let (input, args) ← CLI.takePositiveNatFlag args exeName "input" (default := d.input)
  let (channels?, args) ← CLI.takeFlagValue? args "channels"
  let channels ← match channels? with
    | none => pure d.channels
    | some text => (text.splitOn ",").mapM fun part =>
        match part.trimAscii.toString.toNat? with
        | some n => pure n
        | none => throw s!"{exeName}: --channels takes comma-separated widths, got {text}"
  let (image, args) ← CLI.takePositiveNatFlag args exeName "image" (default := d.image)
  let (patch, args) ← CLI.takePositiveNatFlag args exeName "patch" (default := d.patch)
  let (seq, args) ← CLI.takePositiveNatFlag args exeName "seq" (default := d.seq)
  let (heads, args) ← CLI.takePositiveNatFlag args exeName "heads" (default := d.heads)
  let (vocab, args) ← CLI.takePositiveNatFlag args exeName "vocab" (default := d.vocab)
  let (hidden, args) ← CLI.takePositiveNatFlag args exeName "hidden" (default := d.hidden)
  let (classes, args) ← CLI.takePositiveNatFlag args exeName "classes" (default := d.classes)
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := d.lr)
  let (targets?, args) ← CLI.takeFlagValue? args "targets"
  let targets := targets?.getD d.targets
  unless targets == "labels" || targets == "onehot" do
    throw s!"{exeName}: --targets is labels or onehot, got {targets}"
  let (protocol, args) ← Protocol.parse exeName {} args
  pure ({ arch, batch, width, depth, input, channels, image, patch, seq, heads, vocab, hidden,
          classes, lr, targets, protocol }, args)

/-- Plain SGD at the command line's learning rate. -/
def sgd (o : Options) : optim.Config := optim.sgd { lr := o.lr }

/-- A positive count, or an error naming its flag. -/
def positive (flag : String) (n : Nat) : IO (PLift (0 < n)) :=
  if h : 0 < n then pure ⟨h⟩ else throw <| IO.userError s!"--{flag} must be positive"

/-! ## MLP -/

/-- `input → width → width → 1` with ReLU on a batch of `batch` rows. -/
def mlpModel (batch input width : Nat) : nn.Builder (nn.Sequential [batch, input] [batch, 1]) :=
  nn.Sequential![
    nn.linear input width (batchShape := [batch]),
    nn.op .relu,
    nn.linear width width (batchShape := [batch]),
    nn.op .relu,
    nn.linear width 1 (batchShape := [batch])
  ]

/-- Time the MLP. -/
def mlp (o : Options) : IO Unit := do
  let sample : Sample.Supervised Float [o.batch, o.input] [o.batch, 1] :=
    { input := symmetricTensor 1, target := unitTensor 2 }
  runWorkload o.protocol o.arch
    [field "arch" (Trainer.jsonString "mlp"), field "batch" (toString o.batch),
      field "input" (toString o.input), field "width" (toString o.width)]
    (Trainer.create (mlpModel o.batch o.input o.width)
      { o.runtime with
        objective := .mse, optimizer := sgd o,
        backend := .maintained .cuda, replay := o.protocol.replay })
    (single (classes := none) sample)

/-! ## Convolutional network -/

/-- One stage per entry of `channels` on `3 × image × image` images, `classes` logits. -/
def cnnConfig (image classes : Nat) (channels : List Nat) : nn.CNN.Config 2 :=
  { inChannels := 3
    spatial := [image, image]
    stages := channels.map fun c =>
      { block := { convolution := { outChannels := c, kernel := ![3, 3], padLow := ![1, 1] } }
        pooling := { kernel := ![2, 2], stride := ![2, 2] } }
    classCount := classes }

/-- Time the convolutional network. -/
def cnn (o : Options) : IO Unit := do
  let ⟨hClasses⟩ ← positive "classes" o.classes
  let config := cnnConfig o.image o.classes o.channels
  let fields := [field "arch" (Trainer.jsonString "cnn"), field "batch" (toString o.batch),
    field "image" (toString o.image), field "channels" (jsonNats o.channels),
    field "classes" (toString o.classes)]
  let input : Tensor Float (config.inputShape [o.batch]) := symmetricTensor 1
  if o.targets == "onehot" then
    runWorkload o.protocol o.arch fields
      (Trainer.create (nn.cnn config [o.batch])
        { o.runtime with
          objective := .crossEntropy 1, optimizer := sgd o,
          backend := .maintained .cuda, replay := o.protocol.replay })
      (single (classes := none)
        { input, target := oneHotTensor (s := [o.batch, o.classes]) o.classes classLabel })
  else
    runWorkload o.protocol o.arch fields
      (Trainer.create (nn.cnn config [o.batch])
        { o.runtime with
          target := .labels [o.batch] [] o.classes,
          objective := .crossEntropy 1, optimizer := sgd o, backend := .maintained .cuda,
          replay := o.protocol.replay })
      (single (classes := some o.classes)
        { input, target := labelTensor (s := [o.batch]) o.classes hClasses classLabel })

/-! ## Causal Transformer -/

/-- The GPT-2-style configuration: `heads` heads of width `width / heads`, feed-forward width
`4 * width`, `depth` blocks. -/
def lmConfig (o : Options) : nn.CausalTransformer.Config :=
  { sequenceLength := o.seq
    vocabularySize := o.vocab
    headCount := o.heads
    headWidth := o.width / o.heads
    feedForwardWidth := 4 * o.width
    layerCount := o.depth }

/-- The GPT-2 layout on one-hot tokens: the token table as a one-hot product
(`nn.Embedding.toSequential`), then `nn.CausalTransformer.fromEmbeddings`. This is the
`nn.CausalTransformer.oneHot` of TorchLean before the December 2026 release, which keeps only the
indexed model (`CausalTransformer.indexed`); the benchmark keeps the one-hot form so that its
step is the one the PyTorch and JAX twins take. -/
def oneHotLM (config : nn.CausalTransformer.Config) (batchShape : Shape := [])
    : nn.Builder
      (nn.Sequential
        (config.vocabularyShape batchShape)
        (config.vocabularyShape batchShape)) :=
  match config.validate with
  | .error message =>
    pure <| nn.Sequential.invalid
        (config.vocabularyShape batchShape) (config.vocabularyShape batchShape)
        "CausalTransformer" message
  | .ok () =>
      let modelWidth := config.modelWidth
      do
        let builtTokenEmbedding ←
          (nn.embedding config.vocabularySize modelWidth { weightInit := config.embeddingInit }).map
            (·.toSequential (batchShape ++ [config.sequenceLength]))
        let tokenEmbedding :
            nn.Sequential
              (config.vocabularyShape batchShape)
              (config.embeddingShape batchShape) := by
          simpa [modelWidth, nn.CausalTransformer.Config.vocabularyShape,
            nn.CausalTransformer.Config.embeddingShape,
            nn.CausalTransformer.Config.modelWidth] using builtTokenEmbedding
        let body ← nn.CausalTransformer.fromEmbeddings config batchShape
        pure (tokenEmbedding >>> body)

/-- Time the causal Transformer language model. -/
def transformer (o : Options) : IO Unit := do
  let ⟨hVocab⟩ ← positive "vocab" o.vocab
  unless o.heads > 0 && o.width % o.heads == 0 do
    throw <| IO.userError "--heads must be positive and divide --width"
  let config := lmConfig o
  let fields := [field "arch" (Trainer.jsonString "transformer"), field "batch" (toString o.batch),
    field "seq" (toString o.seq), field "width" (toString o.width),
    field "heads" (toString o.heads), field "depth" (toString o.depth),
    field "vocab" (toString o.vocab)]
  let input : Tensor Float (config.vocabularyShape [o.batch]) := oneHotTensor o.vocab token
  if o.targets == "onehot" then
    runWorkload o.protocol o.arch fields
      (Trainer.create (oneHotLM config [o.batch])
        { o.runtime with
          objective := .crossEntropy 2, optimizer := sgd o,
          backend := .maintained .cuda, replay := o.protocol.replay })
      (single (classes := none)
        { input, target := oneHotTensor o.vocab (nextToken o.seq) })
  else
    runWorkload o.protocol o.arch fields
      (Trainer.create (oneHotLM config [o.batch])
        { o.runtime with
          target := .labels [o.batch, o.seq] [] o.vocab,
          objective := .crossEntropy 2, optimizer := sgd o, backend := .maintained .cuda,
          replay := o.protocol.replay })
      (single (classes := some o.vocab)
        { input, target := labelTensor (s := [o.batch, o.seq]) o.vocab hVocab
            (nextToken o.seq) })

/-! ## Vision Transformer -/

/-- The ViT: `patch × patch` patches embedded into `width` channels, `heads` heads of width
`width / heads`, feed-forward width `4 * width`, `depth` blocks, mean pooling. -/
def vitConfig (o : Options) : nn.ViT.Config 2 :=
  { inChannels := 3
    spatial := [o.image, o.image]
    patchEmbedding :=
      { outChannels := o.width, kernel := ![o.patch, o.patch], stride := ![o.patch, o.patch] }
    headCount := o.heads
    headWidth := o.width / o.heads
    feedForwardWidth := 4 * o.width
    layerCount := o.depth
    classCount := o.classes }

/-- Time the vision Transformer. -/
def vit (o : Options) : IO Unit := do
  let ⟨hClasses⟩ ← positive "classes" o.classes
  unless o.heads > 0 && o.width % o.heads == 0 do
    throw <| IO.userError "--heads must be positive and divide --width"
  let config := vitConfig o
  let fields := [field "arch" (Trainer.jsonString "vit"), field "batch" (toString o.batch),
    field "image" (toString o.image), field "patch" (toString o.patch),
    field "width" (toString o.width), field "heads" (toString o.heads),
    field "depth" (toString o.depth), field "classes" (toString o.classes)]
  let input : Tensor Float (config.inputShape [o.batch]) := symmetricTensor 1
  if o.targets == "onehot" then
    runWorkload o.protocol o.arch fields
      (Trainer.create (nn.vit config [o.batch])
        { o.runtime with
          objective := .crossEntropy 1, optimizer := sgd o,
          backend := .maintained .cuda, replay := o.protocol.replay })
      (single (classes := none)
        { input, target := oneHotTensor (s := [o.batch, o.classes]) o.classes classLabel })
  else
    runWorkload o.protocol o.arch fields
      (Trainer.create (nn.vit config [o.batch])
        { o.runtime with
          target := .labels [o.batch] [] o.classes,
          objective := .crossEntropy 1, optimizer := sgd o, backend := .maintained .cuda,
          replay := o.protocol.replay })
      (single (classes := some o.classes)
        { input, target := labelTensor (s := [o.batch]) o.classes hClasses classLabel })

/-! ## GRU -/

/-- One GRU layer of width `hidden` and a linear head of `classes` logits at every step. -/
def gruConfig (o : Options) : nn.Recurrent.Config :=
  { sequenceLength := o.seq
    inputWidth := o.input
    hiddenWidths := [o.hidden]
    outputWidth := o.classes }

/-- Time the GRU sequence tagger. -/
def gru (o : Options) : IO Unit := do
  let ⟨hClasses⟩ ← positive "classes" o.classes
  let config := gruConfig o
  let fields := [field "arch" (Trainer.jsonString "gru"), field "batch" (toString o.batch),
    field "seq" (toString o.seq), field "input" (toString o.input),
    field "hidden" (toString o.hidden), field "classes" (toString o.classes)]
  let input : Tensor Float (config.inputShape [o.batch]) := symmetricTensor 1
  if o.targets == "onehot" then
    runWorkload o.protocol o.arch fields
      (Trainer.create (nn.Recurrent.gru config [o.batch])
        { o.runtime with
          objective := .crossEntropy 2, optimizer := sgd o,
          backend := .maintained .cuda, replay := o.protocol.replay })
      (single (classes := none)
        { input, target := oneHotTensor o.classes classLabel })
  else
    runWorkload o.protocol o.arch fields
      (Trainer.create (nn.Recurrent.gru config [o.batch])
        { o.runtime with
          target := .labels [o.batch, o.seq] [] o.classes,
          objective := .crossEntropy 2, optimizer := sgd o, backend := .maintained .cuda,
          replay := o.protocol.replay })
      (single (classes := some o.classes)
        { input, target := labelTensor (s := [o.batch, o.seq]) o.classes hClasses classLabel })

/-- Time the architecture of `--arch` under the runtime flags. -/
def run (runtime : Session.Config) (o : Options) : IO Unit :=
  let o := { o with runtime }
  match o.arch with
  | "mlp" => mlp o
  | "cnn" => cnn o
  | "transformer" => transformer o
  | "vit" => vit o
  | _ => gru o

/-- `bench_step`. It runs on CUDA, as every timed twin does: `--device` defaults to `cuda` and
accepts nothing else. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun _ => s!"{exeName} (device=cuda)") run pure (requirements := { device? := some .cuda })

end TorchLeanExamples.Bench.Step.Speed
