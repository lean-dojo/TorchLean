/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.ViT
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLeanTest.Harness
import TorchLean.Tensor.Tactic.Init
public import Aesop.BuiltinRules

/-!
# Batched layers on CUDA against the CPU reference

Linear, convolution, transposed convolution (between two views) and max, average and smooth max
pooling over a minibatch each record one operator node, on CUDA and on the host. A model built from
all five layers is trained for a few SGD updates on both devices from the same initialization, and
the losses and final predictions must agree to binary32 round-off. Updates depend on every
parameter gradient, so the comparison covers both the forward values and the backward passes of the
batched nodes.

One `Op.linear` from width 3 to width 2 without leading axes, recorded on CUDA and differentiated
with a seed whose first entry is a negative zero, must give the bits of `Linear.batchForward` and
of its gradients `Linear.batchBackwardWeight`, `batchBackwardBias` and `batchBackwardInput`
evaluated on the host: the bias gradient is the seed itself, its negative zero included.
`TorchLeanTest.CUDA.Graph` compares the other leading shapes with the CPU rule.

`nn.globalAvgPool` is one mean over the flattened positions of each channel of each sample. Its
per-sample form, `nn.mapLeading` over the batch and channel axes of the mean of one channel's
positions, written out here, runs on the host as the reference that the CUDA pooling must
reproduce. The ViT class token and first-token readout are checked the same way
against per-sequence definitions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Batch
open TorchLean
open TorchLeanTest.Harness (isClose)

/-- Samples in each batched input of these checks. -/
abbrev batchSize : Nat := 3

/-- The spatial extent of the images, 6 by 6. -/
def spatial : Tensor Nat [2] := [6, 6]

/-- A 3 by 3 convolution to 4 channels with padding 1. -/
def convolution : nn.Conv.Config 2 :=
  { outChannels := 4, kernel := ![3, 3], padLow := ![1, 1] }

/-- 2 by 2 pooling with stride 2. -/
def pooling : Shape.Window 2 := { kernel := ![2, 2], stride := ![2, 2] }

/-- A 2 by 2 transposed convolution to 2 channels with stride 2. -/
def upsampling : nn.Conv.Config 2 :=
  { outChannels := 2, kernel := ![2, 2], stride := ![2, 2] }

/-- `[3, 2, 6, 6] → conv → relu → max pool → transpose conv → avg pool → linear → [3, 5]`. -/
def convNet : nn.Builder (nn.Sequential [batchSize, 2, 6, 6] [batchSize, 5]) :=
  nn.Sequential![
    nn.conv spatial convolution (batchShape := [batchSize]) (inChannels := 2),
    nn.op .relu,
    nn.maxPool ([6, 6] : Tensor Nat [2]) pooling (batchShape := [batchSize]) (channels := 4),
    nn.convTranspose ([3, 3] : Tensor Nat [2]) upsampling (batchShape := [batchSize])
      (inChannels := 4),
    nn.avgPool ([6, 6] : Tensor Nat [2]) pooling (batchShape := [batchSize]) (channels := 2),
    nn.op (.reshape (Shape.size_append_eq_size_append_singleton [batchSize] [2, 3, 3])),
    nn.linear 18 5 (batchShape := [batchSize])
  ]

/-- Deterministic values that are distinct across samples, channels and positions. -/
def pattern {s : Shape} (phase : Nat) : Tensor Float s :=
  Tensor.ofFlatFn fun i =>
    Float.ofNat ((i.val * 37 + phase) % 101) / 50.5 - 1.0

/-- One batched sample of images and targets from `pattern`. -/
def imageSample : Sample.Supervised Float [batchSize, 2, 6, 6] [batchSize, 5] :=
  { input := pattern 3, target := pattern 11 }

/--
`nn.globalAvgPool` sample by sample: `nn.functional.mean` of every sample's channel slice, one at a
time.
-/
def perSamplePool : nn.Sequential [batchSize, 4, 6, 6] [batchSize, 4] :=
  let meanSpatial : nn.Layer [6, 6] [] :=
    { kind := "GlobalAvgPool(reference)"
      stateShapes := []
      init := .nil
      forward := fun _ {α} _ _ => fun {m} _ _ => fun x =>
        nn.functional.mean (m := m) (α := α) (s := [6, 6]) x }
  nn.mapLeading [batchSize, 4] (nn.Sequential.fromLayer meanSpatial)

/-- `[3, 2, 6, 6] → conv → relu → global average pool → linear → [3, 5]`. -/
def poolModel (reference : Bool) : nn.Builder (nn.Sequential [batchSize, 2, 6, 6] [batchSize, 5]) :=
  nn.Sequential![
    nn.conv spatial convolution (batchShape := [batchSize]) (inChannels := 2),
    nn.op .relu,
    if reference then pure perSamplePool
    else nn.globalAvgPool ([6, 6] : Tensor Nat [2]) (batchShape := [batchSize]) (channels := 4),
    nn.linear 4 5 (batchShape := [batchSize])
  ]

/-- Train `actual` and `expected` from the same seed and require agreeing losses and outputs. -/
protected def compare (label : String)
    (actual expected : TorchLean.Trainer [batchSize, 2, 6, 6] [batchSize, 5]) : IO Unit := do
  let actual ← actual.open
  let expected ← expected.open
  for step in [0:4] do
    let e ← expected.step imageSample (loss := true)
    let a ← actual.step imageSample (loss := true)
    unless isClose a e 1e-4 1e-4 do
      throw <| IO.userError s!"{label}: loss at update {step} is {a}, reference {e}"
  let e ← expected.predict imageSample.input
  let a ← actual.predict imageSample.input
  for i in List.finRange batchSize do
    for j in List.finRange 5 do
      unless isClose ((a.unstack i).getScalar j) ((e.unstack i).getScalar j) 1e-4 1e-4 do
        throw <| IO.userError
          s!"{label}: prediction [{i}, {j}] is {(a.unstack i).getScalar j}, \
            reference {(e.unstack i).getScalar j}"

/-- The binary64 bit patterns of a tensor's entries, row-major. -/
def words {s : Shape} (x : Tensor Float s) : Array UInt64 :=
  Tensor.foldl (fun out v => out.push v.toBits) #[] x

/-- Nonzero multiples of `1/2` between `-4.5` and `3.5`, distinct across neighbouring positions. -/
def halves {s : Shape} (phase : Nat) : Tensor Float s :=
  Tensor.ofFlatFn fun i => Float.ofNat ((i.val * 5 + phase) % 9) - 4.5

/-- `Op.linear` from width 3 to width 2 at the leading shape `lead`, recorded on CUDA and
differentiated with the seed `seed`: the bits of its value and of the gradients of its weight,
bias and input against the host's `Linear.batchForward` and its gradients. -/
def checkLinear (lead : Shape) (seed : Tensor Float (lead ++ [2])) : IO Unit := do
  let layer : Linear Float 3 2 := { weight := halves 1, bias := halves 2 }
  let x : Tensor Float (lead ++ [3]) := halves 3
  let session ← Session.create (α := Float) { backend := .maintained .cuda }
  let weight ← session.input layer.weight (requiresGrad := true)
  let bias ← session.input layer.bias (requiresGrad := true)
  let input ← session.input x (requiresGrad := true)
  let (out, ()) ← session.apply "linear" (.linear (lead := lead) (inDim := 3) (outDim := 2))
    (weight, bias, input, ())
  let grads ← session.backwardDenseAll out seed
  let same {s : Shape} (what : String) (actual expected : Tensor Float s) : IO Unit :=
    unless words actual == words expected do
      throw <| IO.userError
        s!"CUDA linear at the leading shape {lead}: {what} is {actual.toArray}, \
          the host's {expected.toArray}"
  same "the value" (← session.getValue out) (Linear.batchForward lead layer x)
  same "the weight gradient" (← Session.grad grads weight) (Linear.batchBackwardWeight lead x seed)
  same "the bias gradient" (← Session.grad grads bias) (Linear.batchBackwardBias lead seed)
  same "the input gradient" (← Session.grad grads input)
    (Linear.batchBackwardInput lead layer.weight seed)

/--
Sum of squares of a batch's smooth max pooling over `2 × 2` windows, with the batch itself as the
trained state, so the objective's gradient is the pooling's backward pass.
-/
def smoothObjective (device : Backend.Device) :
    IO (nn.ObjectiveModule Float Float [[batchSize, 4, 6, 6]] []) := do
  let objective ← nn.ObjectiveModule.create
    (α := Float) (β := Float) (stateShapes := [[batchSize, 4, 6, 6]]) (inputShapes := [])
    (dataInputShapes := []) (runtime := { backend := .maintained device })
    (loss := fun {m} _ _ x =>
      (show m (Ops.Ref m Float []) from do
        let pooled ← nn.functional.smoothMaxPool (m := m) (α := Float)
          (leadingShape := [batchSize]) (d := 2) (channels := 4) (inSpatial := [6, 6])
          { kernel := ![2, 2], stride := ![2, 2] } x 4.0
        let squared ← Ops.apply (m := m) .mul (pooled, pooled, ())
        nn.functional.sum (m := m) squared))
    (initState := .cons (pattern 17) .nil)
  pure objective

/-- The CUDA smooth max pooling of the batch has the CPU's gradient, in binary64. -/
def checkSmoothPooling : IO Unit := do
  let expected := (((← (← smoothObjective .cpu).grad .nil .nil)).get 0).to FloatArray
  let actual := (((← (← smoothObjective .cuda).grad .nil .nil)).get 0).to FloatArray
  unless actual.size == expected.size do
    throw <| IO.userError "CUDA batched smooth max pooling: gradient size mismatch"
  for i in [0:expected.size] do
    let a := actual.get! i
    let e := expected.get! i
    unless isClose a e 1e-9 1e-9 do
      throw <| IO.userError
        s!"CUDA batched smooth max pooling: gradient entry {i} is {a}, CPU reference {e}"

/-- Four `2 × 2` patches of width three and a class token, so sequences have five tokens. -/
def vitConfig : nn.ViT.EncoderConfig 2 :=
  { inChannels := 1, spatial := [4, 4]
    patchEmbedding := { outChannels := 3, kernel := ![2, 2], stride := ![2, 2] }
    headCount := 1, headWidth := 3, feedForwardWidth := 4, pooling := .cls }

/-- The per-sequence class token: concatenated in front of each sequence separately. -/
def perSampleClassToken : nn.Sequential (vitConfig.patchTokenShape [batchSize]) [batchSize, 5, 3] :=
  let core : nn.Sequential [4, 3] [5, 3] :=
    nn.Sequential.fromLayer
      { kind := "ViT.ClassToken(reference)"
        stateShapes := [[1, 3]]
        init := .cons (.scheme .zeros) .nil
        forward := fun _ {α} _ _ => fun {m} _ _ => fun classToken x =>
          Ops.apply (m := m) (α := α)
            (.cat (s := .dim 0 [3]) ⟨0, by simp⟩ [1, 4]) (classToken, x, ()) }
  nn.mapLeading [batchSize] core

/-- The per-sequence first-token readout: a slice of each sequence separately. -/
def perSampleFirstToken : nn.Sequential [batchSize, 5, 3] [batchSize, 3] :=
  let core : nn.Sequential [5, 3] [3] :=
    nn.Sequential.fromLayer
      { kind := "ViT.FirstToken(reference)"
        stateShapes := []
        init := .nil
        forward := fun _ {α} _ _ => fun {m} _ _ => fun x =>
          show m (Ops.Ref (m := m) (α := α) [3]) from do
          let row ← Ops.apply (m := m) (α := α)
            (.slice (s := [5, 3]) [⟨0, by decide⟩] [0] [1] [1] (by decide)) (x, ())
          Ops.apply (m := m) (α := α)
            (.reshape (s := Shape.slice [5, 3] [⟨0, by decide⟩] [0] [1] [1]) (t := [3])
              (by decide)) (row, ()) }
  nn.mapLeading [batchSize] core

/-- Class token, first-token readout and a linear head over a batch of patch sequences. -/
def tokenModel (reference : Bool) :
    nn.Builder (nn.Sequential (vitConfig.patchTokenShape [batchSize]) [batchSize, 2]) :=
  nn.Sequential![
    if reference then pure perSampleClassToken
    else pure (nn.ViT.prependClassToken vitConfig [batchSize]),
    if reference then pure perSampleFirstToken
    else pure (nn.ViT.firstToken vitConfig [batchSize]),
    nn.linear 3 2 (batchShape := [batchSize])
  ]

/-- One batched sample of patch tokens and targets from `pattern`. -/
def tokenSample : Sample.Supervised Float (vitConfig.patchTokenShape [batchSize]) [batchSize, 2] :=
  { input := pattern 7, target := pattern 13 }

/-- Train `actual` and `expected` on `tokenSample` and require agreeing losses and outputs. -/
def compareTokens (label : String)
    (actual expected : TorchLean.Trainer (vitConfig.patchTokenShape [batchSize]) [batchSize, 2]) :
    IO Unit := do
  let actual ← actual.open
  let expected ← expected.open
  for step in [0:4] do
    let e ← expected.step tokenSample (loss := true)
    let a ← actual.step tokenSample (loss := true)
    unless isClose a e 1e-4 1e-4 do
      throw <| IO.userError s!"{label}: loss at update {step} is {a}, reference {e}"
  let e ← expected.predict tokenSample.input
  let a ← actual.predict tokenSample.input
  for i in List.finRange batchSize do
    for j in List.finRange 2 do
      unless isClose ((a.unstack i).getScalar j) ((e.unstack i).getScalar j) 1e-4 1e-4 do
        throw <| IO.userError
          s!"{label}: prediction [{i}, {j}] is {(a.unstack i).getScalar j}, \
            reference {(e.unstack i).getScalar j}"

/-- Run every check of this file. -/
def run : IO Unit := do
  let config (device : Backend.Device) :
      TorchLean.Trainer.Config [batchSize, 2, 6, 6] [batchSize, 5] :=
    { backend := .maintained device, optimizer := optim.sgd { lr := 0.05 }, seed := 5 }
  Batch.compare "CUDA batched layers"
    (TorchLean.Trainer.create convNet (config .cuda))
        (TorchLean.Trainer.create convNet (config .cpu))
  checkSmoothPooling
  IO.println "  batched linear, convolution and pooling match the CPU reference"
  -- At the empty leading shape the bias gradient is the seed itself, so its negative zero stays.
  checkLinear [] (Tensor.ofFlatFn fun i => if i.val = 0 then -0.0 else 1.5)
  IO.println "  one linear node without leading axes has the words of Linear.batchForward and \
    its gradients, and a seed's negative zero is its bias gradient"
  Batch.compare "batched global average pooling on CUDA"
    (TorchLean.Trainer.create (poolModel false) (config .cuda))
    (TorchLean.Trainer.create (poolModel true) (config .cpu))
  IO.println "  batched global average pooling matches the per-sample definition"
  let tokenConfig (device : Backend.Device) :
      TorchLean.Trainer.Config (vitConfig.patchTokenShape [batchSize]) [batchSize, 2] :=
    { backend := .maintained device, optimizer := optim.sgd { lr := 0.05 }, seed := 5 }
  compareTokens "batched ViT class token on CPU"
    (TorchLean.Trainer.create (tokenModel false) (tokenConfig .cpu))
    (TorchLean.Trainer.create (tokenModel true) (tokenConfig .cpu))
  compareTokens "batched ViT class token on CUDA"
    (TorchLean.Trainer.create (tokenModel false) (tokenConfig .cuda))
    (TorchLean.Trainer.create (tokenModel true) (tokenConfig .cpu))
  IO.println "  batched ViT class token and readout match the per-sample definitions"

end TorchLeanTest.CUDA.Batch
