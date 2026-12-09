/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Sample
public import TorchLean.Tensor.Cumulative
public import TorchLean.NN.Models.Diffusion.ForwardProcess
public import TorchLean.NN.Models.Diffusion.ImageDDIM
public import TorchLean.Tensor.Operations
public import TorchLean.Tensor.Reduce.Fold

/-!
# Diffusion Models

`nn.NoisePredictor.plain` and `nn.NoisePredictor.residual` build convolutional epsilon predictors
from a `nn.NoisePredictor.Config`. The `Diffusion` namespace holds the dataset-independent
`Schedule` and the training-sample builder `Diffusion.trainingSample`, which work over `Float`: a
schedule is a table of coefficients that `Schedule.create` checks by `Float` comparisons, and a
sample is data, in the `Float` of the samples that `Trainer.trainStream` takes and converts to the
arithmetic it trains in. The spec definitions they call, such as `VPSchedule` and `qSampleAt`, are
generic in the scalar, and so are this module's `normalNoise`, `unitToSignedUnit` and
`isNonincreasingAlphaBarSequence`, the check of a schedule's coefficients. DDIM sampling runs the
spec's `TorchLean.Diffusion.ImageDDIM.sample`, generic too, which visits the noisy states in reverse
order, from the last one or a given start down to the first.

The runnable examples decide where data comes from (CIFAR-10, ImageNet-style folders, synthetic
artifacts). The predictors and the training-sample builder are shape-parametric and can be reused
by tests and examples.

The predictors are ours and stay small. Ho, Jain and Abbeel (2020) use a U-Net and give it `t`
through a Transformer sinusoidal embedding (their Section 4), and `NoisePredictor` appends `t` as
one constant input channel. `unitToSignedUnit` is the `[-1, 1]` data scaling of their Section 3.3,
for data already in `[0, 1]`. `Diffusion.trainingSample` builds the pair `(x_t, ε)` of their
Algorithm 1. Algorithm 1 draws `t` uniformly, and `trainingSample` takes the state
`Schedule.index step`, the training step cycled as `step % T`. A `Schedule` holds
the coefficients of the noisy states, `VPSchedule.noisyAlphaBars` for `Schedule.linear`, so entry
`i` is their step `t = i + 1`, and `Schedule.alphaBar` reads it with the spec's `stateAlphaBar`.

References:
- Jonathan Ho, Ajay Jain, and Pieter Abbeel (2020), "Denoising Diffusion Probabilistic Models",
  NeurIPS 2020, arXiv:2006.11239, Sections 3.3 and 4, Algorithm 1.
-/

@[expose] public section

namespace TorchLean


open TorchLean.Tensor

namespace nn

/-- Configuration for a convolutional diffusion-noise predictor. -/
structure NoisePredictor.Config (d : Nat) where
  /-- Number of channels in the denoised sample. -/
  dataChannels : Nat
  /-- Size of each sample axis, written as a literal such as `[32, 32]`. -/
  spatial : Tensor Nat [d]
  /-- Hidden channel width. -/
  hiddenChannels : Nat := 32
  /--
  Radius of the same-padding convolution kernel on each axis.

  A radius of `1` gives the usual kernel size `3`. Same padding keeps every convolution on the
  sample grid, so each residual branch preserves the grid by construction.
  -/
  kernelRadius : Fin d → Nat := fun _ => 1

namespace NoisePredictor.Config

/-- Validate the complete epsilon-predictor geometry before allocating convolution parameters. -/
def validate {d : Nat} (config : NoisePredictor.Config d) :
    Except String Unit := do
  if config.dataChannels = 0 then
    throw "Diffusion.NoisePredictor: data channel count must be positive"
  if config.spatial.prod = 0 then
    throw "Diffusion.NoisePredictor: input spatial dimensions must be positive"
  if config.hiddenChannels = 0 then
    throw "Diffusion.NoisePredictor: hidden channel count must be positive"

/-- Input shape, with one extra channel carrying diffusion time. -/
abbrev inputShape {d : Nat} (config : NoisePredictor.Config d)
    (batchShape : Shape := []) : Shape :=
  batchShape ++
    (Shape.dim (config.dataChannels + 1) (config.spatial.to Shape))

/-- Output shape matching the denoised data channels. -/
abbrev outputShape {d : Nat} (config : NoisePredictor.Config d)
    (batchShape : Shape := []) : Shape :=
  batchShape ++ (Shape.dim config.dataChannels (config.spatial.to Shape))

end NoisePredictor.Config

namespace NoisePredictor

/--
Same-padding convolution from `inChannels` to `outChannels` channels on the sample grid. An
empty grid gives the invalid-configuration placeholder that model validation rejects.
-/
def conv {d : Nat}
    (config : NoisePredictor.Config d) (batchShape : Shape)
    (inChannels outChannels : Nat) :
    nn.Builder (nn.Sequential
      (batchShape ++ (Shape.dim inChannels (config.spatial.to Shape)))
      (batchShape ++ (Shape.dim outChannels (config.spatial.to Shape)))) := by
  if config.spatial.prod = 0 then
    exact pure <| nn.Sequential.invalid
      (batchShape ++ (Shape.dim inChannels (config.spatial.to Shape)))
      (batchShape ++ (Shape.dim outChannels (config.spatial.to Shape)))
      "Diffusion.NoisePredictor"
      "Diffusion.NoisePredictor: input spatial dimensions must be positive"
  else
    let geometry := Shape.Window.samePadding config.kernelRadius
    have preservesSize : geometry.convOutputSpatial config.spatial = config.spatial :=
      Shape.Window.convOutputSpatial_samePadding config.spatial config.kernelRadius
    simpa [preservesSize] using
      (nn.conv config.spatial (geometry.convolution outChannels)
        (batchShape := batchShape) (inChannels := inChannels))

/-- Build one independently seeded residual block whose branch is conv, relu and conv. -/
def residualBlock {d : Nat}
    (config : NoisePredictor.Config d) (batchShape : Shape) :
    nn.Builder (nn.Sequential
      (batchShape ++ (Shape.dim config.hiddenChannels (config.spatial.to Shape)))
      (batchShape ++ (Shape.dim config.hiddenChannels (config.spatial.to Shape)))) := do
  let block ← nn.Sequential![
    conv config batchShape config.hiddenChannels config.hiddenChannels,
    nn.op .relu,
    conv config batchShape config.hiddenChannels config.hiddenChannels
  ]
  pure (nn.residual block)

/--
Build a minimal epsilon-predictor conv net:
`conv -> relu -> conv -> relu -> conv -> relu -> conv`.

The first three convolutions output `hiddenChannels` channels, and the last returns
`dataChannels` noise values at every spatial position.
-/
def plain {d : Nat}
    (config : NoisePredictor.Config d) (batchShape : Shape := []) :
    nn.Builder
      (nn.Sequential (config.inputShape batchShape) (config.outputShape batchShape)) :=
  match config.validate with
  | .error message =>
      pure <| nn.Sequential.invalid
        (config.inputShape batchShape) (config.outputShape batchShape)
        "Diffusion.NoisePredictor" message
  | .ok () =>
      nn.Sequential![
        conv config batchShape
          (config.dataChannels + 1) config.hiddenChannels,
        nn.op .relu,
        conv config batchShape
          config.hiddenChannels config.hiddenChannels,
        nn.op .relu,
        conv config batchShape
          config.hiddenChannels config.hiddenChannels,
        nn.op .relu,
        conv config batchShape
          config.hiddenChannels config.dataChannels
      ]

/--
Build a same-resolution residual epsilon predictor.

Architecture:

`stem conv -> relu -> residual block -> relu -> residual block -> relu -> output conv`

Each residual block preserves `hiddenChannels :: spatial` and computes
$x+\operatorname{conv}(\operatorname{relu}(\operatorname{conv}(x)))$. The skip adds the block's
input unchanged, while its branch learns a correction at the same resolution. There is no U-Net
downsampling, upsampling or multi-scale skip concatenation.
-/
def residual {d : Nat}
    (config : NoisePredictor.Config d)
    (batchShape : Shape := []) :
    nn.Builder
      (nn.Sequential (config.inputShape batchShape) (config.outputShape batchShape)) :=
  match config.validate with
  | .error message =>
      pure <| nn.Sequential.invalid
        (config.inputShape batchShape) (config.outputShape batchShape)
        "Diffusion.NoisePredictor" message
  | .ok () =>
      nn.Sequential![
        conv config batchShape
          (config.dataChannels + 1) config.hiddenChannels,
        nn.op .relu,
        residualBlock config batchShape,
        nn.op .relu,
        residualBlock config batchShape,
        nn.op .relu,
        conv config batchShape
          config.hiddenChannels config.dataChannels
      ]

end NoisePredictor

end nn

namespace Diffusion

/-- Map a tensor from the unit interval to the signed unit interval. -/
def unitToSignedUnit {α : Type} [Storage α] [Context α] {shape : Shape} (x01 : Tensor α shape) :
    Tensor α shape :=
  TorchLean.Tensor.map (fun value => 2 * value - 1) x01

/--
Deterministic epsilon tensor of approximately standard normal noise (`Random.normal`) for an
arbitrary diffusion shape, in any scalar with a context.

The key comes from `Random.keyOf seed step`, so examples and artifact generation can
reproduce the same noising path without ambient randomness.
-/
def normalNoise {α : Type} [Storage α] [Context α] {shape : Shape} (seed step : Nat) :
    Tensor α shape :=
  let key : UInt64 := Random.keyOf (seed := seed) (counter := step)
  Random.normal (α := α) key (s := shape)

/-- Diffusion sample layout: arbitrary batch axes followed by channels and spatial axes. -/
@[simp] abbrev sampleShape (batchShape : Shape) (channels : Nat)
    {d : Nat} (spatial : Tensor Nat [d]) : Shape :=
  batchShape ++ (Shape.dim channels (spatial.to Shape))

/-- Whether each cumulative coefficient is at most the one before it, as adding noise requires. -/
def isNonincreasingAlphaBarSequence {α : Type} [Storage α] [LE α]
    [DecidableRel ((· ≤ ·) : α → α → Prop)] {steps : Nat} (values : Tensor α [steps]) : Bool :=
  (Tensor.foldl
    (fun (state : Option α × Bool) value =>
      match state with
      | (none, valid) => (some value, valid)
      | (some previous, valid) => (some value, valid && value <= previous))
    (none, true) values).2

/--
A validated, nonempty diffusion schedule.

The constructor is private so runnable code never carries a separate proof that the coefficient
tensor can be indexed. Use `Schedule.create` for loaded coefficients or `Schedule.linear` for the
standard linear beta schedule.
-/
structure Schedule (steps : Nat) where
  private mk ::
  /-- The cumulative coefficients of the noisy states, entry `i` that of spec state `i + 1`. -/
  alphaBars : Tensor Float [steps]
  /-- Internal invariant that lets `index` cycle natural-number training steps. -/
  nonempty : steps ≠ 0

namespace Schedule

/--
Accept a coefficient tensor as a schedule when it has at least one step and its values are finite,
lie in `[0, 1]` and never increase.
-/
@[no_expose] def create {steps : Nat} (alphaBars : Tensor Float [steps]) :
    Except String (Schedule steps) :=
  if h : steps = 0 then
    .error "Diffusion.Schedule: must contain at least one step"
  else
    let valid :=
      Tensor.foldl (fun valid value => valid && nn.functional.isInUnitInterval value) true alphaBars
    if !valid then
      .error "Diffusion.Schedule: coefficients must be finite values in [0, 1]"
    else if !isNonincreasingAlphaBarSequence alphaBars then
      .error "Diffusion.Schedule: cumulative coefficients must be nonincreasing"
    else
      .ok ⟨alphaBars, h⟩

/-- A schedule built by `Schedule.create` stores the supplied coefficients unchanged. -/
theorem alphaBars_of_create_eq_ok {steps : Nat} {alphaBars : Tensor Float [steps]}
    {schedule : Schedule steps} (h : Schedule.create alphaBars = .ok schedule) :
    schedule.alphaBars = alphaBars := by
  unfold Schedule.create at h
  by_cases hs : steps = 0
  · simp [hs] at h
  · by_cases hv :
        Tensor.foldl (fun valid value =>
            valid && nn.functional.isInUnitInterval value) true alphaBars
    · by_cases hn : isNonincreasingAlphaBarSequence alphaBars
      · simp only [hs, hv, hn, dite_false, Bool.not_true, Bool.false_eq_true, ite_false,
          Except.ok.injEq] at h
        rw [← h]
      · simp [hs, hv, hn] at h
    · simp [hs, hv] at h

/--
Build the standard linear beta schedule from finite beta endpoints in `[0, 1)`. The stored
coefficients are `VPSchedule.noisyAlphaBars` of `VPSchedule.linear`, the running products of its
alpha values in one `Tensor.cumprod`, checked by `Schedule.create`.
-/
def linear (steps : Nat) (betaStart betaEnd : Float) :
    Except String (Schedule steps) := do
  unless betaStart.isFinite && betaEnd.isFinite do
    throw "Diffusion.Schedule: beta endpoints must be finite"
  unless 0.0 <= betaStart && betaStart < 1.0 do
    throw "Diffusion.Schedule: beta start must be in [0, 1)"
  unless 0.0 <= betaEnd && betaEnd < 1.0 do
    throw "Diffusion.Schedule: beta end must be in [0, 1)"
  Schedule.create (Diffusion.VPSchedule.linear steps betaStart betaEnd).noisyAlphaBars

/-- Cycle an arbitrary logical step through this schedule. -/
def index {steps : Nat} (schedule : Schedule steps) (step : Nat) : Fin steps :=
  ⟨step % steps, Nat.mod_lt step (Nat.pos_of_ne_zero schedule.nonempty)⟩

/-- The cumulative coefficient of a logical training step: that of spec state
`schedule.index step + 1`, read with `stateAlphaBar`. -/
def alphaBar {steps : Nat} (schedule : Schedule steps) (step : Nat) : Float :=
  Diffusion.stateAlphaBar schedule.alphaBars (schedule.index step).succ

end Schedule

/--
Append a constant time channel to every sample in `batchShape`.

The input layout is `batchShape × channels × spatial`. The result preserves the batch and spatial
axes and changes only the channel count from `c` to `c + 1`.
-/
def appendTimeChannel {α : Type} [Storage α]
    (batchShape : Shape) {d c : Nat} (spatial : Tensor Nat [d])
    (x : Tensor α (sampleShape batchShape c spatial))
    (tNorm : α) :
    Tensor α (sampleShape batchShape (c + 1) spatial) :=
  Tensor.concatAfter batchShape x (Tensor.full (sampleShape batchShape 1 spatial) tNorm)

/--
Build an epsilon-prediction training sample whose input carries
`ImageDDIM.timeOfIndex (schedule.index step)` as one extra constant channel.

By default `(seed, step)` determines reproducible Gaussian noise, and `noise := ...` passes a
fixed tensor. Both use the same noising formula:

$x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon$, with target
$\varepsilon$.
-/
def trainingSample (batchShape : Shape) {d c T : Nat}
    (spatial : Tensor Nat [d]) (schedule : Schedule T)
    (x0 : Tensor Float (sampleShape batchShape c spatial)) (step : Nat) (seed : Nat := 0)
    (noise : Tensor Float (sampleShape batchShape c spatial) := normalNoise seed step) :
    TorchLean.Sample.Supervised Float
      (sampleShape batchShape (c + 1) spatial)
      (sampleShape batchShape c spatial) :=
  { input := appendTimeChannel batchShape spatial
      (Diffusion.qSampleAt (schedule.alphaBar step) x0 noise)
      (Diffusion.ImageDDIM.timeOfIndex (schedule.index step))
    target := noise }

end Diffusion

end TorchLean
