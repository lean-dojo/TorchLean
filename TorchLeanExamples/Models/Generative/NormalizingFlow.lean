/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean realnvp
  scripts/lake.sh exe torchlean glow
-/

module

public import TorchLean.NN.Models.NormalizingFlow
public import TorchLean.Tensor.Reduce.Fold
public import TorchLean.NN.CLI.Trainer
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train

/-!
# RealNVP on two moons and Glow on small images

`torchlean realnvp` fits `nn.realNVP` to 64 points of two moons, the interleaved half circles of
`sklearn.datasets.make_moons`, centred and jittered. `torchlean glow` fits `nn.glow` to 16
two-channel `4 × 4` images of crossed stripes with noise. Both minimize the negative
log-likelihood, exact by the change of variables, with Adam, and print it before and after
training in nats per sample. Each flow takes the whole training set as one batch
(`batchShape := [n]`), so a step records one tape. Each run then inverts the trained flow: it
reports how far `f⁻¹(f(x))` lands from the training samples and maps a few standard normal draws
back to samples.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Generative.NormalizingFlow
open TorchLean

/-- The negative log-likelihood of the flow's `logProb` as the trainer objective, against no
target (`Target.none`). -/
def objective {batchShape : Shape} : autograd.Model.Loss batchShape .none :=
  .custom "flow negative log-likelihood" fun {_} _ _ => fun {_} _ _ => fun logProb =>
    Loss.negativeLogLikelihood logProb

/-- Train `flow`'s `logProb` on the batches `samples` for `steps` steps, then print the losses,
the round-trip error on the first batch and the first `draws` samples of the trained flow. -/
def fitAndSample {batchShape event : Shape} (name : String) (runtime : Trainer.RunConfig)
    (flow : nn.NormalizingFlow batchShape event)
    (samples : Array (autograd.Model.Target.Sample Float (batchShape ++ event) .none))
    (steps draws : Nat) : IO Unit := do
  let trainer := Trainer.create flow.logProb { runtime with target := .none, objective }
  let session ← trainer.open
  let (before, after) ← session.fullBatch samples steps
  IO.println s!"{name} (device={runtime.device.cliName}): {samples.size * batchShape.size} \
    samples, {steps} steps, negative log-likelihood {before} -> {after}"
  let trained : TensorPack Float (nn.Sequential.stateShapes flow.logProb) ← session.state
  let state : TensorPack Float flow.stateShapes := flow.ofLogProbState trained
  if h : 0 < samples.size then
    let x := (samples[0]'h).input
    match flow.inverse state (← IO.ofExcept (flow.functionalCall state x)).1 with
    | some back =>
      IO.println s!"  max |f⁻¹(f(x)) - x| on the first batch: {Tensor.maxAbsDiff back x}"
    | none => IO.println "  the trained flow has a singular 1x1 convolution"
  match flow.sample state 0 with
  | some draw =>
    let values := draw.toArray
    for k in [0:min draws batchShape.size] do
      IO.println s!"  sample {k}: {values.extract (k * event.size) ((k + 1) * event.size)}"
  | none => IO.println "  the trained flow has a singular 1x1 convolution"

/-! ## RealNVP on two moons -/

/-- Training points. -/
abbrev points : Nat := 64

/-- Coordinate `c` of point `i` of the two moons, centred at the origin: on the upper half circle
for even `i`, on the lower one, shifted right and down, for odd `i`, with a normal jitter of
standard deviation `0.05` on each coordinate. -/
def moon (i c : Nat) : Float :=
  let angle := Float.ofNat (i / 2) * Float.acos (-1) / Float.ofNat (points / 2 - 1)
  let (x, y) :=
    if i % 2 == 0 then (Float.cos angle - 0.5, Float.sin angle - 0.25)
    else (0.5 - Float.cos angle, 0.25 - Float.sin angle)
  (if c == 0 then x else y) + 0.05 * Random.normalScalar 7 (2 * i + c)

/-- The points as one batch, against no target. -/
def moons : Array (autograd.Model.Target.Sample Float [points, 2] .none) :=
  #[{ input := Tensor.ofCoordFn fun (⟨i, _⟩, ⟨c, _⟩, _) => moon i c
      target := Tensor.scalar 0 }]

/-- Four couplings, each network two hidden layers of 32. -/
def realNVPConfig : nn.RealNVP.Config := {}

/-- Default RealNVP settings: Adam at rate `0.005`. -/
def realNVPRunConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.005 } }

/-- The RealNVP of `runtime`'s seed on batches of `points`. -/
def realNVP (runtime : Trainer.RunConfig) : nn.NormalizingFlow [points] [2] :=
  nn.build runtime.seed (nn.realNVP 2 realNVPConfig (batchShape := [points]))

/-- Fit RealNVP to the moons for 200 steps and sample it. -/
def realNVPMain (args : List String) : IO Unit := do
  let runtime ← Trainer.RunConfig.parseCommandLine "realnvp" args realNVPRunConfig
  fitAndSample "realnvp" runtime (realNVP runtime) moons 200 4

/-! ## Glow on small images -/

/-- Training images. -/
abbrev images : Nat := 16

/-- Pixel `(i, j)` of channel `c` of image `k`: vertical stripes in channel 0 and horizontal ones in
channel 1, of values `±1`, the sign alternating with `k`, plus normal noise of standard deviation
`0.1`. -/
def image (k c i j : Nat) : Float :=
  let stripe : Float := if (if c == 0 then j else i) % 2 == 0 then 1 else -1
  let sign : Float := if k % 2 == 0 then 1 else -1
  sign * stripe + 0.1 * Random.normalScalar 23 (((k * 2 + c) * 4 + i) * 4 + j)

/-- The images as one batch, against no target. -/
def stripes : Array (autograd.Model.Target.Sample Float [images, 2, 4, 4] .none) :=
  #[{ input := Tensor.ofCoordFn fun (⟨k, _⟩, ⟨c, _⟩, ⟨i, _⟩, ⟨j, _⟩, _) => image k c i j
      target := Tensor.scalar 0 }]

/-- Four Glow steps with 16 hidden channels. -/
def glowConfig : nn.Glow.Config := {}

/-- Default Glow settings: Adam at rate `0.005`. -/
def glowRunConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.005 } }

/-- The Glow of `runtime`'s seed on batches of `images`. -/
def glow (runtime : Trainer.RunConfig) : nn.NormalizingFlow [images] [2, 4, 4] :=
  nn.build runtime.seed (nn.glow 2 [4, 4] glowConfig (batchShape := [images]))

/-- Fit Glow to the striped images for 100 steps and sample it. -/
def glowMain (args : List String) : IO Unit := do
  let runtime ← Trainer.RunConfig.parseCommandLine "glow" args glowRunConfig
  fitAndSample "glow" runtime (glow runtime) stripes 100 2

end TorchLeanExamples.Models.Generative.NormalizingFlow
