/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.FNO
public import TorchLean.NN.Models.KAN
public import TorchLean.NN.Models.Recurrent
public import TorchLean.NN.Models.UNet
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Model

/-!
# Minibatches as one operator per operation

Recurrent layers, KANs and FNOs over a batch, the buffer update of batch normalization and the CUDA
transposed convolution run as operators (native calls, for the last) over the whole minibatch, on
the device of the session.

- `checkKANFNO`: that KAN at `[4]` and that FNO at `[3]`, trained for three SGD updates from the
  seed of their per-sample forms, give those forms' losses and predictions to `1e-9` relative in
  binary64.
- `checkRecurrentValues`: each of those layers, and a two-layer LSTM with a linear head at every
  step (`nn.Recurrent.lstm`), trained at batch `[4]` and at `[2, 3]` for three SGD updates from the
  seed of its per-sequence form (`nn.mapLeading`), gives the losses and predictions of that form to
  `1e-9` relative in binary64.
- `checkUNet`: a one-level U-Net over `4 × 4` images (`nn.unet`), built at the batch `[3]`, trained
  for three SGD updates from the seed of its per-image form (`nn.mapLeading` of the U-Net of one
  image), gives that form's losses and predictions to `1e-9` relative in binary64.
- `checkBatchNormUpdate`: the buffer update of `nn.Layer.batchNorm` over `[4, 3, 5]` (a
  one-dimensional batch norm over sequences), issued through the session's hook, records its
  operators on the session's tape, leaves the running statistics on the device of a CUDA session,
  keeps the momentum's host copy (so later steps read it without a readback), and writes the moving
  averages of the batch mean and the unbiased batch variance of each channel
  computed here on the host, to `1e-12` relative.
- `checkNormReplay` (CUDA): a linear map followed by `nn.Layer.batchNorm` trained with replays
  on launches replays at every step after the first, and its six steps give the losses and the
  state bits (running statistics included) of the steps without replay, so a buffer update runs
  inside a replay region and leaves no buffer of the replay held.
- `checkConvTransposeCalls` (CUDA): a decoder of two transposed convolutions (`nn.convTranspose`)
  makes the same number of native calls in a training step at batch 1 and at batch 8: the step's
  calls do not grow with the batch, as they would sample by sample.

`run device` runs the checks on a session of `device`, and the suite runs them on CUDA.
-/

@[expose] public section

namespace TorchLeanTest.Models.Minibatch
open TorchLean
open TorchLeanTest.Harness (isClose)
open TorchLeanTest.Harness.Model (pattern)

/-- Time steps of the recurrent checks. -/
abbrev steps : Nat := 5

/-- Input width of the recurrent checks. -/
abbrev inputWidth : Nat := 3

/-- Hidden width of the recurrent checks. -/
abbrev hiddenWidth : Nat := 4

/-- A recurrent layer of the checks over the batch shape `lead`. -/
abbrev Recurrent : Type 1 :=
  (lead : Shape) →
    nn.Builder (nn.Sequential (lead ++ [steps] ++ [inputWidth]) (lead ++ [steps] ++ [hiddenWidth]))

/-- The layers of the checks, with their names. -/
def layers : List (String × Recurrent) :=
  [ ("rnn", fun lead => nn.rnn steps inputWidth hiddenWidth lead)
  , ("gru", fun lead => nn.gru steps inputWidth hiddenWidth lead)
  , ("gru resetBefore", fun lead => nn.gru steps inputWidth hiddenWidth lead .resetBefore)
  , ("lstm", fun lead => nn.lstm steps inputWidth hiddenWidth lead) ]

/-- The per-sequence form of a layer over `lead`: the layer without a batch, mapped over `lead`
one sequence at a time. -/
def perSequence (layer : Recurrent) (lead : Shape) :
    nn.Builder
      (nn.Sequential (lead ++ [steps] ++ [inputWidth]) (lead ++ [steps] ++ [hiddenWidth])) := do
  let core ← layer []
  pure (by simpa using nn.mapLeading lead core)

/-- A two-layer KAN from three inputs through four hidden to two outputs, over `lead`. -/
def kan (lead : Shape) : nn.Builder (nn.Sequential (lead ++ [3]) (lead ++ [2])) :=
  nn.kan { inputWidth := 3, hiddenWidths := [4], outputWidth := 2 } lead

/-- A two-block FNO over eight grid points with two retained modes and width three. -/
abbrev fnoConfig : nn.FNO.Config 1 :=
  { spatial := [8], modes := [2], width := 3, layerCount := 2 }

/-- `fnoConfig`'s model over `lead`. -/
def fno (lead : Shape) :
    nn.Builder (nn.Sequential (fnoConfig.inputShape lead) (fnoConfig.outputShape lead)) :=
  nn.fno fnoConfig lead

/-- The per-sample form of `kan` over `lead`: the KAN of one sample mapped over `lead`. -/
def kanPerSample (lead : Shape) : nn.Builder (nn.Sequential (lead ++ [3]) (lead ++ [2])) := do
  let model ← kan []
  pure (nn.mapLeading lead model)

/-- The per-sample form of `fno` over `lead`: the FNO of one field mapped over `lead`. -/
def fnoPerSample (lead : Shape) :
    nn.Builder (nn.Sequential (fnoConfig.inputShape lead) (fnoConfig.outputShape lead)) := do
  let model ← fno []
  pure (nn.mapLeading lead model)

/-- Train `actual` and `expected` for three SGD updates on one sample and require agreeing losses
and predictions. -/
def compare {σ τ : Shape} (label : String) (device : Backend.Device)
    (actual expected : nn.Builder (nn.Sequential σ τ)) : IO Unit := do
  let config : Trainer.RunConfig :=
    { backend := .maintained device, seed := 5, optimizer := optim.sgd { lr := 0.1 }
      precision := .binary64 }
  let actual ← (Trainer.create actual { config with objective := .mse }).open
  let expected ← (Trainer.create expected { config with objective := .mse }).open
  let sample : Sample.Supervised Float σ τ := { input := pattern 3, target := pattern 11 }
  for update in [0:3] do
    let e ← expected.step sample (loss := true)
    let a ← actual.step sample (loss := true)
    unless isClose a e 1e-9 1e-9 do
      throw <| IO.userError s!"{label} on {device.cliName}: loss at update {update} is {a}, the \
        per-sequence form's {e}"
  let e := (← expected.predict sample.input).toArray
  let a := (← actual.predict sample.input).toArray
  unless a.size == e.size && (a.zip e).all fun (x, y) => isClose x y 1e-9 1e-9 do
    throw <| IO.userError s!"{label} on {device.cliName}: predictions {a}, the per-sequence \
      form's {e}"

/-- A two-layer LSTM of widths 4 and 2 with a linear head of width 3 at every step, over `lead`. -/
def stackedLSTM (lead : Shape) :
    nn.Builder (nn.Sequential (lead ++ [steps, inputWidth]) (lead ++ [steps, 3])) :=
  nn.Recurrent.lstm
    { sequenceLength := steps, inputWidth, hiddenWidths := [4, 2], outputWidth := 3 }
    lead

/-- Every batched layer, and the stacked LSTM, against its per-sequence form at `[4]` and at
`[2, 3]`. -/
def checkRecurrentValues (device : Backend.Device) : IO Unit := do
  for lead in [[4], [2, 3]] do
    for (name, layer) in layers do
      compare s!"{name} at {lead}" device (layer lead) (perSequence layer lead)
    compare s!"two-layer LSTM with a head at {lead}" device (stackedLSTM lead) (do
      let model ← stackedLSTM []
      pure (nn.mapLeading lead model))

/-- The KAN at `[4]` and the FNO at `[3]` against their per-sample forms. -/
def checkKANFNO (device : Backend.Device) : IO Unit := do
  compare "kan at [4]" device (kan [4]) (kanPerSample [4])
  compare "fno at [3]" device (fno [3]) (fnoPerSample [3])

/-- A one-level U-Net over `4 × 4` single-channel images with two base channels. -/
def unetConfig : nn.UNet.Config 2 :=
  { inChannels := 1, baseChannels := 2, outChannels := 1, spatial := [4, 4]
    pooling := { kernel := ![2, 2], stride := ![2, 2] }
    upsampling := { kernel := ![2, 2], stride := ![2, 2] } }

/-- The U-Net built at the batch `[3]` against its per-image form. -/
def checkUNet (device : Backend.Device) : IO Unit :=
  compare "U-Net at [3]" device (nn.unet unetConfig [3]) (do
    let model ← nn.unet unetConfig []
    pure (nn.mapLeading [3] model))

/-- The batch normalization of the update check: four sequences of three channels and five
positions. -/
abbrev normShape : Shape := [4, 3, 5]

/-- The buffer update of `nn.Layer.batchNorm 4 3 [5]` from its initial state on `x`, issued
through the eager hook on a session on `device`: the tape grows by the update's operators, the
running statistics are device values on CUDA, and they are the moving averages of the batch
statistics of each channel computed here. -/
def checkBatchNormUpdate (device : Backend.Device) : IO Unit := do
  let layer := nn.Layer.batchNorm 4 3 [5] (momentum := 0.25)
  let x : Tensor Float normShape := pattern 7
  let session ← Session.create (α := Float) { backend := .maintained device }
  match layer.initState with
  | .cons weight (.cons bias (.cons mean (.cons variance (.cons momentum .nil)))) =>
    let weight ← Param.create weight
    let bias ← Param.create bias
    let mean ← Param.create mean (requiresGrad := false)
    let variance ← Param.create variance (requiresGrad := false)
    let momentum ← Param.create momentum (requiresGrad := false)
    let refs : Pack (TensorRef Float) layer.stateShapes :=
      .cons (← session.use weight) (.cons (← session.use bias) (.cons (← session.use mean)
        (.cons (← session.use variance) (.cons (← session.use momentum) .nil))))
    let input ← session.input x
    let before := (← session.tape.get).size
    ReaderT.run (layer.bufferEffect.observe (m := SessionM Float) (α := Float) layer.roles .train
      refs input) session
    let after := (← session.tape.get).size
    unless after > before do
      throw <| IO.userError s!"batch norm on {device.cliName}: the buffer update recorded no \
        operator on the session's tape, so it did not run with the session's operators"
    if device == .cuda then
      if ← Param.hostCurrent mean then
        throw <| IO.userError "batch norm on cuda: the running mean is a host value after the \
          update, so the update ran on the host"
    unless ← Param.hostCurrent momentum do
      throw <| IO.userError s!"batch norm on {device.cliName}: the momentum has no host copy after \
        the update, so the next step reads it back from the device again"
    Param.syncToHost mean
    Param.syncToHost variance
    let meanValues := (← Param.getHostValue mean).toArray
    let varianceValues := (← Param.getHostValue variance).toArray
    for c in List.range 3 do
      let entries := Id.run do
        let mut out := #[]
        for b in List.range 4 do
          for p in List.range 5 do
            out := out.push (x.toArray[(b * 3 + c) * 5 + p]!)
        out
      let n := entries.size.toFloat
      let batchMean := entries.foldl (· + ·) 0 / n
      let batchVariance :=
        entries.foldl (fun acc v => acc + (v - batchMean) * (v - batchMean)) 0 / n
      let expectedMean := 0.75 * 0 + 0.25 * batchMean
      let expectedVariance := 0.75 * 1 + 0.25 * (batchVariance * (n / (n - 1)))
      unless isClose meanValues[c]! expectedMean 1e-12 1e-12 &&
          isClose varianceValues[c]! expectedVariance 1e-12 1e-12 do
        throw <| IO.userError s!"batch norm on {device.cliName}: channel {c} has running mean \
          {meanValues[c]!} and variance {varianceValues[c]!}, expected {expectedMean} and \
          {expectedVariance}"
  | _ => throw <| IO.userError "batch norm: unexpected state layout"

/-- Six SGD updates of a linear map followed by `nn.Layer.batchNorm` over `[4, 3, 5]` on CUDA,
with replays off or on: the losses, the bits of the state (running statistics included) and the
replay launches of each step. -/
def trainNorm (replay : Bool) : IO (Array Float × Array UInt64 × Array Nat) := do
  let model : nn.Builder (nn.Sequential normShape normShape) := nn.Sequential![
    nn.linear 5 5 [4, 3],
    pure (nn.Sequential.fromLayer (nn.Layer.batchNorm 4 3 [5] (momentum := 0.25)))
  ]
  let trainer ← (Trainer.create model
    { backend := .maintained .cuda, seed := 5, optimizer := optim.sgd { lr := 0.1 },
      objective := .mse, deterministic := true, replay }).open
  let sample : Sample.Supervised Float normShape normShape :=
    { input := pattern 3, target := pattern 11 }
  let mut losses := #[]
  let mut launched := #[]
  for _ in [0:6] do
    let launches ← LibTorch.Replay.launches
    losses := losses.push (← trainer.step sample (loss := true))
    launched := launched.push ((← LibTorch.Replay.launches) - launches)
  pure (losses, (← trainer.state).bits, launched)

/-- A model with batch normalization (a linear map over sequences) replays on CUDA from its second
step on, every step (a written buffer that kept a tensor of the replay would keep the next step's
region from opening), and its replayed steps give the losses and state bits, running statistics
included, of the steps run one call at a time. -/
def checkNormReplay : IO Unit := do
  let (eagerLosses, eagerState, _) ← trainNorm false
  let (losses, state, launched) ← trainNorm true
  unless (launched.extract 1 launched.size).all (· > 0) do
    throw <| IO.userError s!"batch norm with replays on: graph launches per step {launched}; every \
      step after the first should replay"
  unless losses == eagerLosses && state == eagerState do
    throw <| IO.userError s!"batch norm with replays on: losses {losses} and the state differ from \
      the steps without replay ({eagerLosses})"

/-- A 2 by 2 transposed convolution to three channels with stride 2. -/
def upsampling : nn.Conv.Config 2 :=
  { outChannels := 3, kernel := ![2, 2], stride := ![2, 2] }

/-- A 3 by 3 transposed convolution to one channel. -/
def widening : nn.Conv.Config 2 :=
  { outChannels := 1, kernel := ![3, 3] }

/-- `[b, 2, 3, 3] → transposed conv → relu → transposed conv → [b, 1, 8, 8]`. -/
def decoder (b : Nat) : nn.Builder (nn.Sequential [b, 2, 3, 3] [b, 1, 8, 8]) :=
  nn.Sequential![
    nn.convTranspose ([3, 3] : Tensor Nat [2]) upsampling (batchShape := [b]) (inChannels := 2),
    nn.op .relu,
    nn.convTranspose ([6, 6] : Tensor Nat [2]) widening (batchShape := [b]) (inChannels := 3)
  ]

/-- The native calls (`LibTorch.nativeCounter .calls`) of the second SGD update of `decoder b` on
CUDA. -/
def decoderStepCalls (b : Nat) : IO Nat := do
  let trainer ← (Trainer.create (decoder b)
    { backend := .maintained .cuda, seed := 5, optimizer := optim.sgd { lr := 0.1 },
      objective := .mse }).open
  let sample : Sample.Supervised Float [b, 2, 3, 3] [b, 1, 8, 8] :=
    { input := pattern 3, target := pattern 11 }
  let _ ← trainer.step sample (loss := true)
  let before ← LibTorch.nativeCounter .calls
  let _ ← trainer.step sample (loss := true)
  return (← LibTorch.nativeCounter .calls) - before

/-- A training step of the decoder makes as many native calls at batch 8 as at batch 1. -/
def checkConvTransposeCalls : IO Unit := do
  let one ← decoderStepCalls 1
  let eight ← decoderStepCalls 8
  unless one > 0 do
    throw <| IO.userError "transposed convolution: no native call counted in a CUDA step"
  unless eight == one do
    throw <| IO.userError s!"transposed convolution: a decoder step makes {eight} native calls at \
      batch 8 and {one} at batch 1, so the batch is not one call"

/-- Run every check of this file on `device`. -/
def run (device : Backend.Device) : IO Unit := do
  checkRecurrentValues device
  checkKANFNO device
  checkUNet device
  checkBatchNormUpdate device
  if device == .cuda then
    checkConvTransposeCalls
    checkNormReplay
  IO.println s!"  minibatches on {device.cliName}: recurrent layers, the KAN and the FNO match \
    their per-sample forms, the U-Net matches its per-image form, and the \
    batch-norm update runs with the session's operators{if device == .cuda then
      ", a transposed convolution is one native call over the batch, and batch norm replays with \
      the bits of its steps without replay" else ""}"

end TorchLeanTest.Models.Minibatch
