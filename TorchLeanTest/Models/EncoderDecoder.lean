/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder.EncoderDecoder
public import TorchLean.NN.Models.DeepONet
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.Trainer.Session
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Model

/-!
# The encoder-decoder Transformer and DeepONet train

`run device` trains four models through `Trainer.create` on `device` from fixed seeds and checks
the mean training loss of their samples before and after:

| model | layers | steps | threshold |
| --- | --- | --- | --- |
| `nn.encoderDecoder`, copy | original: post-norm LayerNorm, ReLU, attention biases | 120 | 0.25 |
| `nn.encoderDecoder`, copy | T5-style: pre-norm RMSNorm, gated GELU, no biases | 120 | 0.25 |
| `nn.encoderDecoder`, copy | LLaMA-style: RMSNorm, SwiGLU, RoPE, one key-value head | 120 | 0.25 |
| `nn.deepONet`, antiderivative | MLP branch and trunk | 200 | 2e-3 |

The copy task copies 4 tokens of 5, with 8 sequences a batch and 2 batches; the antiderivative
data are `a sin(πx) + c cos(πx)` at 8 sensors, 32 rows a batch, 2 batches.

A cross-entropy of `0.25` on the copy task needs the target rows to read the source rows through
the cross-attention (without it the loss stays near `log 4 ≈ 1.39`), and the causal target mask
holds the start token apart (the target row of position `t` is token `t - 1` of the source). The
initial DeepONet loss is about `0.05`.

It also checks that a decoder layer returns its memory rows unchanged (`exact`, on `device`), so
stacked layers all read the encoder's output.
-/

@[expose] public section

namespace TorchLeanTest.Models.EncoderDecoder
open TorchLean

/-- Four target positions copied from four source positions of a vocabulary of five (token 0 is
the start token), batch 8, width 8. -/
abbrev B := 8
abbrev T := 4
abbrev V := 5
abbrev D := 8

/-- The original Transformer layer: post-norm LayerNorm, ReLU, attention biases. -/
def original : nn.TransformerEncoderLayer.Config :=
  { headCount := 2, headWidth := 4, feedForwardWidth := 16, activation := .relu,
    attentionInputBias := true, attentionOutputBias := true }

/-- A T5-style layer: pre-norm RMSNorm, gated tanh GELU, no biases. -/
def t5 : nn.TransformerEncoderLayer.Config :=
  { headCount := 2, headWidth := 4, feedForwardWidth := 16, activation := .geluTanh,
    normalizeFirst := true, rmsNorm := true, gatedFeedForward := true }

/-- A LLaMA-style layer: pre-norm RMSNorm, SwiGLU, RoPE, 2 heads sharing 1 key-value head. -/
def llama : nn.TransformerEncoderLayer.Config :=
  { headCount := 2, headWidth := 4, feedForwardWidth := 16, activation := .silu,
    normalizeFirst := true, rmsNorm := true, gatedFeedForward := true, rope? := some {},
    keyValueHeadCount? := some 1 }

/-- The copy model of one encoder and one decoder layer of `layer`. -/
def copyModel (layer : nn.TransformerEncoderLayer.Config) :
    nn.Builder (nn.Sequential [B, T + T, V] [B, T, V]) := do
  let sourceEmbedding ← nn.Sequential![nn.linear V D (batchShape := [B, T]),
    nn.sinusoidalPositionalEncoding [B]]
  let encoder ← nn.transformerEncoder { layerCount := 1, layer } (sequenceLength := T)
    (modelWidth := D) (batchShape := [B])
  let targetEmbedding ← nn.Sequential![nn.linear V D (batchShape := [B, T]),
    nn.sinusoidalPositionalEncoding [B]]
  let decoder ← nn.transformerDecoder { layerCount := 1, layer } (sourceLength := T)
    (targetLength := T) (modelWidth := D) (batchShape := [B])
  let head ← nn.linear D V (batchShape := [B, T])
  pure (nn.encoderDecoder [B] sourceEmbedding encoder targetEmbedding decoder head)

/-- Source token `t` of sequence `b` of batch `k`, in `1 .. 4`. -/
def source (k b t : Nat) : Nat := 1 + (7 * b + 3 * t + 5 * k + b * t) % (V - 1)

/-- Batch `k`: the one-hot source rows, then the one-hot shifted target (the start token, then the
first three source tokens); the labels are the source tokens. -/
def copySample (k : Nat) : Sample.Supervised Float [B, T + T, V] [B, T] (Fin V) :=
  { input := Tensor.ofFlatFn fun i =>
      let row := i.val / V
      let b := row / (T + T)
      let r := row % (T + T)
      let token := if r < T then source k b r else if r == T then 0 else source k b (r - T - 1)
      if token == i.val % V then 1 else 0
    target := Tensor.ofFlatFn fun i =>
      ⟨source k (i.val / T) (i.val % T) % V, Nat.mod_lt _ (by decide)⟩ }

/-- The DeepONet of 8 sensors and one coordinate: MLP branch and trunk onto 16 features. -/
def deepONetModel : nn.Builder (nn.Sequential [32, 8 + 1] [32, 1]) := do
  let branch ← nn.mlp 8 (1 * 16) { hiddenWidths := [32] } (batchShape := [32])
  let trunk ← nn.Sequential![nn.mlp 1 16 { hiddenWidths := [32] } (batchShape := [32]),
    nn.op .relu]
  pure (nn.deepONet branch trunk)

/-- Batch `k` of the antiderivative operator: `u = a sin(πx) + c cos(πx)` at the sensors
`x_i = i / 7`, a query `y`, and `∫₀^y u = a (1 - cos(πy)) / π + c sin(πy) / π`. -/
def deepONetSample (k : Nat) : Sample.Supervised Float [32, 8 + 1] [32, 1] :=
  let pi := 3.141592653589793
  let a (b : Nat) := Float.sin (1.3 * (b + 32 * k).toFloat + 0.4)
  let c (b : Nat) := Float.cos (0.7 * (b + 32 * k).toFloat + 1.1)
  let y (b : Nat) := (((b * 37 + k * 11) % 64).toFloat + 0.5) / 64
  { input := Tensor.ofFlatFn fun i =>
      let b := i.val / 9
      let j := i.val % 9
      if j < 8 then
        let x := j.toFloat / 7
        a b * Float.sin (pi * x) + c b * Float.cos (pi * x)
      else y b
    target := Tensor.ofFlatFn fun i =>
      let b := i.val
      a b * (1 - Float.cos (pi * y b)) / pi + c b * Float.sin (pi * y b) / pi }

/-- A decoder layer returns its memory rows unchanged: rows `[0, 4)` of its output are rows
`[0, 4)` of its input, every word. -/
def memoryPasses (device : Backend.Device) : IO Unit := do
  let layer := nn.build 3 (nn.transformerDecoderLayer original (sourceLength := T)
    (targetLength := T) (modelWidth := D) (batchShape := [B]))
  let session ← (Trainer.create layer { backend := .maintained device }).open
  -- Multiples of `1/16`, exact in binary32, the trainer's default format.
  let x : Tensor Float [B, T + T, D] := Tensor.ofFlatFn fun i => ((i.val * 7) % 33).toFloat / 16 - 1
  let y ← session.predict x
  let rows (t : Tensor Float [B, T + T, D]) : Array Float :=
    ((List.range (B * (T + T) * D)).filter fun i => (i / D) % (T + T) < T).toArray.map
      fun i => t.toArray[i]!
  unless rows y == rows x do
    throw <| IO.userError s!"decoder layer ({device.cliName}): the memory rows changed"
  IO.println s!"  decoder layer ({device.cliName}): memory rows unchanged"

/-- The training checks and the memory check on `device`. -/
def run (device : Backend.Device) : IO Unit := do
  memoryPasses device
  for (name, layer) in [("encoder-decoder, original", original), ("encoder-decoder, T5-style", t5),
      ("encoder-decoder, LLaMA-style", llama)] do
    let trainer := Trainer.create (copyModel layer)
      { target := .labels [B, T] [] V, objective := .crossEntropy 2,
        optimizer := optim.adam { lr := 0.02 }, backend := .maintained device, seed := 5 }
    let session ← trainer.open
    let data : Data.Dataset [B, T + T, V] [B, T] (some V) :=
      .float (pure (Data.SampleStream.mk 2 fun k => copySample k.val))
    let bound ← session.bind data
    if h : 0 < bound.size then
      -- The training loss of each batch before its step: the mean over both batches at the start
      -- and at the end.
      let mut losses : Array Float := #[]
      for s in [0:120] do
        let l : Float ← bound.step #[⟨s % bound.size, Nat.mod_lt _ h⟩] (loss := true)
        losses := losses.push l
      let before := (losses[0]! + losses[1]!) / 2
      let after := (losses[118]! + losses[119]!) / 2
      Harness.Model.expectLower name device 0.25 before after
    else throw <| IO.userError "empty copy dataset"
  let trainer := Trainer.create deepONetModel
    { objective := .mse, optimizer := optim.adam { lr := 0.01 }, backend := .maintained device,
      seed := 5 }
  let session ← trainer.open
  let (before, after) ← session.fullBatch #[deepONetSample 0, deepONetSample 1] 200
  Harness.Model.expectLower "DeepONet" device 2e-3 before after

end TorchLeanTest.Models.EncoderDecoder
