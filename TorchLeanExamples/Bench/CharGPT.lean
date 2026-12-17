/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Models.Sequence.CharGPT
public import TorchLean.NN.CLI.Training.Command

/-!
# The character GPT of Karpathy's lecture under the paired-training protocol

`bench_gpt` trains `chargpt`'s model (`CharGPT.modelConfig`, the `karpathy` preset by default: six
pre-normalized blocks of width 384 with six heads, ReLU feed-forward layers four times as wide,
dropout `0.2` on the attention and feed-forward outputs, context 256, `N(0, 0.02)` initialization)
on tiny Shakespeare with AdamW (torch's defaults, learning rate `3e-4`) at batch 64.

The first 90% of the characters train and the rest validate, as in `chargpt`. Where `chargpt` draws
its windows from its own generator, `bench_gpt` reads them:

- `--batch-order PATH` holds the start of every training window, `batch` of them per update
  (little-endian `uint32`, a start `i` takes the characters `i, ..., i + 256` of the training
  split);
- `--eval-order PATH` holds the starts of the validation windows, `batch` per evaluation batch,
  and every evaluation averages the loss over all of them, in evaluation mode (no dropout).

`--optimizer sgd` trains with plain SGD at `--lr` instead of AdamW (the training-curve comparison).

The validation loss is evaluated before training, every `--eval-every` updates and after the last,
and logged with the bits of its binary64 value. The protocol flags `--save-init`, `--steps` and
`--metrics-out` are those of `CLI.Training.ReplayOptions`.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.CharGPT
open TorchLean
open TorchLeanExamples.Models.Sequence.CharGPT (modelConfig buildAlphabet)

/-- The command's name. -/
def exeName : String := "bench_gpt"

/-- The command's flags. -/
structure Flags where
  corpus : System.FilePath
  width : Nat
  heads : Nat
  layers : Nat
  dropout : Float
  batch : Nat
  context : Nat
  lr : Float
  /-- Plain SGD instead of AdamW. -/
  sgd : Bool
  evalEvery : Nat
  evalOrder : System.FilePath
  protocol : CLI.Training.ReplayOptions

/-- Parse the command's flags, with the defaults of the `karpathy` preset. -/
def parse (args : List String) : Except String (Flags × List String) := do
  let p := Models.Sequence.CharGPT.Preset.full
  let (corpus, args) ← CLI.takePathFlag args "data-file"
    (default := "data/text/tiny_shakespeare.txt")
  let (width, args) ← CLI.takePositiveNatFlag args exeName "width" (default := p.modelWidth)
  let (heads, args) ← CLI.takePositiveNatFlag args exeName "heads" (default := p.attentionHeads)
  let (layers, args) ← CLI.takePositiveNatFlag args exeName "layers"
    (default := p.transformerLayers)
  let (dropout, args) ← CLI.takeNonnegativeFloatFlag args exeName "dropout"
    (default := p.dropoutProbability)
  let (batch, args) ← CLI.takePositiveNatFlag args exeName "batch-size" (default := p.batchSize)
  let (context, args) ← CLI.takePositiveNatFlag args exeName "seq-len" (default := p.contextLength)
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := p.lr)
  let (evalEvery, args) ← CLI.takeNatFlag args "eval-every" (default := p.evalEvery)
  let (evalOrder?, args) ← CLI.takePathFlag? args "eval-order"
  let some evalOrder := evalOrder? | throw s!"{exeName}: --eval-order PATH is required"
  let (optimizer?, args) ← CLI.takeFlagValue? args "optimizer"
  let sgd ← match optimizer?.getD "adamw" with
    | "adamw" => pure false
    | "sgd" => pure true
    | other => throw s!"{exeName}: --optimizer must be adamw or sgd, got {other}"
  let (protocol, args) ← CLI.Training.ReplayOptions.parse args
  pure ({ corpus, width, heads, layers, dropout, batch, context, lr, sgd, evalEvery, evalOrder,
          protocol }, args)

/-- Train under the protocol of the module docstring. -/
def run (runtime : Session.Config) (flags : Flags) : IO Unit := do
  if flags.dropout >= 1.0 then throw <| IO.userError s!"{exeName}: --dropout must be below 1"
  if flags.width % flags.heads != 0 then
    throw <| IO.userError s!"{exeName}: --heads must divide --width"
  let text ← IO.FS.readFile flags.corpus
  let alphabet := buildAlphabet text
  let unknown : Fin alphabet.size ←
    if h : 0 < alphabet.size then pure ⟨0, h⟩
    else throw <| IO.userError s!"{exeName}: the corpus has no characters"
  let tok := Text.Tokenizer.fromAlphabet alphabet unknown (unknownCharacter := '?')
  let vocabularySize := tok.vocabularySize
  have hVocabularySize : vocabularySize ≠ 0 := by
    intro h
    have hAlphabet : alphabet.size = 0 := by
      simpa [vocabularySize, tok, Text.Tokenizer.fromAlphabet] using h
    rw [hAlphabet] at unknown
    exact Fin.elim0 unknown
  have : NeZero vocabularySize := ⟨hVocabularySize⟩
  let batch := flags.batch
  let context := flags.context
  let config := modelConfig context vocabularySize flags.width flags.heads flags.layers
    flags.dropout
  let model : nn.Builder (nn.IndexedModel (config.tokenShape [batch])
      (config.vocabularyShape [batch]) (Fin config.vocabularySize)) :=
    nn.CausalTransformer.indexed config [batch]
  let trainer := Trainer.create model
    { runtime with
      optimizer :=
        if flags.sgd then optim.sgd { lr := flags.lr } else optim.adamW { lr := flags.lr }
      target := .labels (config.tokenShape [batch]) [] config.vocabularySize
      objective := .crossEntropy 2 }
  let encoded := tok.encode text
  let allTokens ← CLI.orThrow exeName <| Tensor.checkIndices vocabularySize (Tensor.from encoded)
  let trainCount := encoded.size * 9 / 10
  let validationCount := encoded.size - trainCount
  let trainTokens := Tensor.window allTokens trainCount 0 unknown
  let valTokens := Tensor.window allTokens validationCount trainCount unknown
  let windows {count : Nat} (tokens : Tensor (Fin vocabularySize) [count]) (starts : Array Nat) :
      IO (autograd.Model.Target.Sample Float (config.tokenShape [batch])
        (.labels (config.tokenShape [batch]) [] config.vocabularySize)
        (some config.vocabularySize)) := do
    for s in starts do
      unless s + context < count do
        throw <| IO.userError s!"{exeName}: window start {s} runs past the {count} tokens"
    pure <| Data.CausalLM.tokenSample [batch] context <|
      Tensor.stack 0 fun (b : Fin batch) =>
        Tensor.window tokens (context + 1) (starts.getD b.val 0) unknown
  let order ← Data.readBatchOrder (← flags.protocol.requireOrder exeName) batch
  let evalOrder ← Data.readBatchOrder flags.evalOrder batch
  let evalBatches ← evalOrder.mapM (windows valTokens)
  let steps := flags.protocol.budget order.size
  let session ← trainer.open
  if let some path := flags.protocol.saveInit? then session.save path
  let metrics ← flags.protocol.openLog "bench-out"
  let evalLoss : IO Float :=
    session.loss (batch := true) (Data.SampleStream.mk evalBatches.size fun i => evalBatches[i])
  let mut last ← evalLoss
  metrics.eval 0 [("val_loss", last)] (withBits := true)
  for step in [0:steps] do
    let sample ← windows trainTokens (order.getD step default)
    let _ ← metrics.update step (session.step sample (loss := true))
    let done := step + 1
    if done == steps || (flags.evalEvery != 0 && done % flags.evalEvery == 0) then
      last ← evalLoss
      metrics.eval done [("val_loss", last)] (withBits := true)
  metrics.finish exeName steps [("val_loss", last)]
    [("vocabulary", toString vocabularySize), ("train_tokens", toString trainCount)]
  IO.println s!"{exeName}: {steps} updates, validation loss {last}"

/-- `bench_gpt`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun runtime => s!"{exeName} (device={runtime.device.cliName})") run pure

end TorchLeanExamples.Bench.CharGPT
