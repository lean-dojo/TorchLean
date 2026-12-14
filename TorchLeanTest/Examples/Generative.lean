/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context.Rational
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Model
public import TorchLeanTest.Harness.Sequence
public import TorchLeanExamples.Models.Generative.Autoencoder
public import TorchLeanExamples.Models.Generative.Diffusion

/-!
# The generative example models

The model of `torchlean autoencoder`, imported from its example: dense `16 → 8 → 4 → 8 → 16` with
ReLU and a final logistic function. It learns to reproduce four vectors with Adam on the mean
squared error.

The epsilon predictor of `torchlean diffusion` (`Diffusion.noisePredictor`): `3 × 3`
convolutions with same padding, ReLU and two residual sums, on the image and one channel holding
the time. `checkPredictorExact` compares its loss and gradient in native `Float` with the exact
ones over `ℚ`, and `checkDiffusion` trains it through the example's `Diffusion.fit`, then denoises
with the example's DDIM sampler.

`checks` gives the CUDA checks: the same trainings on CUDA, from the same initial parameters,
against their host runs.
-/

@[expose] public section

namespace TorchLeanTest.Examples.Generative

open TorchLean
open TorchLeanTest.Harness (Check expect)
open TorchLeanTest.Harness.Exact (floatOfRat)
open TorchLeanTest.Harness.Model
open TorchLeanTest.Harness.Sequence (scientific)
open TorchLeanExamples.Models.Generative
open scoped TorchLean.RationalAlgebraic

/-- Vector `k` of the autoencoder task as its own target: entry `i` is `3/4` where bit `k` of `i`
is set and `1/4` elsewhere, four distinct patterns of eight high and eight low entries. -/
def pattern (k : Nat) :
    Sample.Supervised Float (Autoencoder.dataShape 1) (Autoencoder.dataShape 1) :=
  let x : Tensor Float (Autoencoder.dataShape 1) :=
    Tensor.ofFlatFn fun i => if (i.val >>> k) % 2 == 1 then 0.75 else 0.25
  { input := x, target := x }

/-- The four vectors of the autoencoder task. -/
def patterns :
    Array (Sample.Supervised Float (Autoencoder.dataShape 1) (Autoencoder.dataShape 1)) :=
  (Array.range 4).map pattern

/-- The `autoencoder` trainer of the example, Adam on the mean squared error. -/
def autoencoderTrainer (device : Backend.Device) :
    TorchLean.Trainer (Autoencoder.dataShape 1) (Autoencoder.dataShape 1) :=
  Trainer.create (Autoencoder.model 1)
    { backend := .maintained device, optimizer := optim.adam { lr := 0.01 }, objective := .mse }

/-- The number of updates of the training, every one on all four vectors. -/
def steps : Nat := 300

/-- Train `autoencoder` on the four vectors. -/
def trainAutoencoder (device : Backend.Device) (updates : Nat := steps) :
    IO (Learned (autoencoderTrainer device)) :=
  trainSession (autoencoderTrainer device) patterns updates

/-- Require every coordinate of the session's predictions to lie within `tolerance` of the
target. -/
def expectReconstructed {σ τ : Shape} {trainer : TorchLean.Trainer σ τ} (label : String)
    (session : Trainer.Session trainer) (samples : Array (Sample.Supervised Float σ τ))
    (tolerance : Float) : IO Unit := do
  let mut worst : Float := 0
  for sample in samples do
    let prediction : Tensor Float τ ← session.predict sample.input
    for (p, t) in prediction.toArray.zip sample.target.toArray do
      worst := max worst (Float.abs (p - t))
  expect s!"{label}: worst reconstruction error {worst}, above {tolerance}" (worst ≤ tolerance)
  IO.println s!"  {label}: every reconstructed coordinate within {worst} (≤ {tolerance})"

/-! ## The epsilon predictor against `ℚ` -/

/-- The value `((37 k + phase) mod 101 - 50) / 256`, in `[-50/256, 50/256]`. -/
def patternValue (phase k : Nat) : ℚ :=
  ((((k * 37 + phase) % 101 : Nat) : ℚ) - 50) / 256

/-- The example's epsilon predictor on images of one channel and `2 × 2` pixels, with two hidden
channels, from the seed 0. -/
def exactPredictor :
    nn.Sequential (Diffusion.conditionedShape 1 2 2) (Diffusion.imageShape 1 2 2) :=
  nn.build 0 (Diffusion.noisePredictor 1 2 2 2)

/-- The state of `exactPredictor`, its input and its target. -/
abbrev exactShapes : List Shape :=
  nn.Sequential.stateShapes exactPredictor ++
    [Diffusion.conditionedShape 1 2 2, Diffusion.imageShape 1 2 2]

/-- The mean squared error of `exactPredictor`, over its state, its input and its target. -/
def exactLoss : Program Float (exactShapes ++ []) Shape.scalar :=
  autograd.Model.program exactPredictor autograd.Model.Loss.mse

/-- The pack whose entries, tensor after tensor and row-major, are those of `p` from `offset`. -/
def packOfEntries {β : Type} [Storage β] [Inhabited β] (p : Array β) (offset : Nat) :
    (ss : List Shape) → TensorPack β ss
  | [] => .nil
  | s :: rest =>
    .cons (Tensor.ofFlatFn fun k => p[offset + k.val]!)
      (packOfEntries p (offset + Shape.size s) rest)

/-- The number of state entries of `exactPredictor`. -/
def stateSize : Nat := ((nn.Sequential.stateShapes exactPredictor).map Shape.size).sum

/-- The mean squared error of `exactPredictor` over `ℚ` at the entries `p`: the state, then the
eight entries of the input and the four of the target. -/
def exactLossAt (p : Array ℚ) : Except String ℚ := do
  let output ← nn.Sequential.functionalCall exactPredictor
    (packOfEntries p 0 (nn.Sequential.stateShapes exactPredictor))
    (Tensor.ofFlatFn fun k => p[stateSize + k.val]!)
  let y := output.toArray
  pure <| (List.range 4).foldl (fun total k =>
    let d := y[k]! - p[stateSize + 8 + k]!
    total + d * d) 0 / 4

/--
`exactPredictor` takes its state, input and target from `patternValue 5`, binary64 numbers. Every
operation of the predictor is rational, so over `ℚ` it computes the loss exactly.

- The loss on the CPU tape in native `Float` must be within `1e-12 (1 + L)` of the exact `L`.
- Along each of the 221 coordinates, the central differences of the exact loss at the steps
  `2^-60` and `2^-61` must agree exactly. Away from a ReLU kink the predictor is affine along one
  coordinate, so the loss is a quadratic there and both are its derivative.
- The tape gradient in native `Float` must be within `1e-12 (1 + |g|)` of that derivative `g`, at
  every coordinate.

No roundoff theorem covers the predictor, so the tolerances are estimates: each value is at most
six convolutions deep, and on this grid every convolution output is a sum of eight products and a
bias, so the roundings stay within a few hundred units in the last place of the largest value. The
observed errors are zero: the loss and every gradient entry in `Float` are the binary64 roundings
of the values over `ℚ`.
-/
def checkPredictorExact : IO Unit := do
  let size := stateSize + 12
  let p : Array ℚ := (Array.range size).map (patternValue 5)
  let exact ← IO.ofExcept (exactLossAt p)
  let module ← nn.ObjectiveModule.create (α := Float) (β := Unit) (stateShapes := exactShapes)
    (inputShapes := []) (loss := exactLoss) (initState := packOfEntries (p.map floatOfRat) 0 _)
  let (gradient, value) ← module.grad .nil .nil (value := true)
  let gradient := (TensorPack.bits gradient).map Float.ofBits
  let loss := value.item
  let lossError := Float.abs (loss - floatOfRat exact) / (1 + floatOfRat exact)
  expect s!"diffusion predictor: loss {loss} in Float, {floatOfRat exact} over ℚ"
    (lossError ≤ 1e-12)
  expect s!"diffusion predictor: {gradient.size} gradient entries for {size}"
    (gradient.size == size)
  let mut gradientError : Float := 0
  for e in [0:size] do
    let along (x : ℚ) : IO ℚ := IO.ofExcept (exactLossAt (p.set! e x))
    let slope (h : ℚ) : IO ℚ := do
      pure (((← along (p[e]! + h)) - (← along (p[e]! - h))) / (2 * h))
    let derivative ← slope (1 / 2 ^ 60)
    let finer ← slope (1 / 2 ^ 61)
    expect s!"diffusion predictor: along coordinate {e} the differences \
      {floatOfRat derivative} and {floatOfRat finer} differ" (derivative == finer)
    let error := Float.abs (gradient[e]! - floatOfRat derivative) /
      (1 + Float.abs (floatOfRat derivative))
    expect s!"diffusion predictor gradient entry {e}: {gradient[e]!} in Float, \
      {floatOfRat derivative} over ℚ" (error ≤ 1e-12)
    gradientError := max gradientError error
  IO.println s!"  diffusion predictor: Float loss within {scientific lossError} (1 + L) and \
    gradient within {scientific gradientError} (1 + |g|) of ℚ"

/-! ## Training and denoising -/

/-- The clean image of the diffusion training: the constant `-1/2`, `0` and `1/2` in its three
channels. -/
def cleanImage : Tensor Float (Diffusion.imageShape 3 4 4) :=
  Tensor.ofFlatFn fun i => (i.val / 16).toFloat / 2 - 0.5

/-- The schedule of the training: five steps, the betas linear from `1/8` to `5/8`. -/
def schedule : IO (TorchLean.Diffusion.Schedule 5) :=
  IO.ofExcept (TorchLean.Diffusion.Schedule.linear 5 0.125 0.625)

/-- The options of the training: `updates` Adam updates at `lr = 0.01`, each averaging four
noisings (`accumulate`), the five-step schedule and eight hidden channels, no images written. -/
def diffusionOptions (updates : Nat) : Diffusion.Options :=
  { training := { steps := updates, accumulate := 4, logDestination := .disabled, lr := 0.01 }
    schedule := { timesteps := 5, betaStart := 0.125, betaEnd := 0.625 }
    artifacts :=
      { reconstructStep? := none, samplePPM? := none, referencePPM? := none, noisyPPM? := none
        reconstructPPM? := none }
    hiddenChannels := 8 }

/-- The number of updates of the host training. -/
def diffusionSteps : Nat := 400

/-- Train the epsilon predictor through the example's `fit` on the clean image, on `device`. -/
def trainDiffusion (device : Backend.Device) (updates : Nat) :
    IO (Trainer.StreamResult (Diffusion.conditionedShape 3 4 4) (Diffusion.imageShape 3 4 4)) := do
  let (_, trained) ← Diffusion.fit (c := 3) (h := 4) (w := 4) { backend := .maintained device }
    (pure ⟨1, Tensor.stackLeading fun _ => cleanImage⟩) (diffusionOptions updates) (← schedule)
  pure trained

/-- The sample of the clean image at timestep `k` of `built`, with the noise of the seed 1 at the
counter `k`. `fit` draws every noise from the seed 0. -/
def heldOutSample (built : TorchLean.Diffusion.Schedule 5) (k : Nat) :
    Sample.Supervised Float (Diffusion.conditionedShape 3 4 4) (Diffusion.imageShape 3 4 4) := by
  simpa [Diffusion.conditionedShape, Diffusion.imageShape] using
    TorchLean.Diffusion.trainingSample (c := 3) [Diffusion.batchSize] ([4, 4] : Tensor Nat [2])
      built (by simpa [Diffusion.imageShape] using cleanImage) k (seed := 1)

/-- The mean of the squares of the entries of `x`. -/
def meanSquare {s : Shape} (x : Tensor Float s) : Float :=
  (x.toArray.foldl (fun total v => total + v * v) 0) / x.toArray.size.toFloat

/--
The diffusion example's training loop learns the noise of the clean image on the host.

`fit` evaluates the loss on the clean image noised to the middle timestep, `ᾱ = 105/256`, where
the noise has unit variance: the initial loss is near `1`, and the final one must be below half of
it and below `0.1`, a predictor that explains nine tenths of the noise. The noise of a fixed image
is a function of the noisy image and the time, `ε = (x_t - √ᾱ x0) / √(1 - ᾱ)`, so the task has a
predictor of loss zero.

On noise the training never drew, at each of the five timesteps, the mean loss must be below
`0.1` too. DDIM with the trained predictor from the clean image noised to the middle timestep with
fresh noise must then come at least four times closer to the clean image than the noisy image is,
in mean square: a noise error of mean square `L` moves a reconstruction by `(1 - ᾱ)/ᾱ · L < 0.15`
at `L < 0.1`, a quarter of the noisy image's mean squared distance near
`(1 - √ᾱ)² · 1/6 + (1 - ᾱ) ≈ 0.61`. The run goes from `0.994` to `0.0396`, the held-out loss is
at most `0.0985`, at the first timestep, and DDIM restores the image to `0.0448` from `0.741`.

The CUDA check trains on CUDA for `cudaSteps` updates from the same initial parameters, and the
losses of its curve after `0`, `8` and `16` updates must be within `1e-3 (1 + |host|)` of the host
run's: both run in binary32 and differ only in the order of the CUDA reductions.
-/
def checkDiffusion : Check :=
  { name := "diffusion"
    run := do
      let trained ← trainDiffusion .cpu diffusionSteps
      let curve := trained.curve.values "loss"
      let before := curve[0]!
      let after := curve.back!
      expect s!"diffusion: loss {before} -> {after}, expected below {before / 2} and 0.1"
        (after < before / 2 && after < 0.1)
      let built ← schedule
      let mut heldOut : Float := 0
      for k in [0:5] do
        let sample := heldOutSample built k
        let prediction ← trained.trained.predict sample.input
        let loss := meanSquare (prediction - sample.target)
        expect s!"diffusion: held-out loss {loss} at timestep {k}, expected below 0.1" (loss < 0.1)
        heldOut := max heldOut loss
      let index := built.index 2
      let noise := TorchLean.Diffusion.normalNoise (shape := Diffusion.imageShape 3 4 4) 1 5
      let noisy := TorchLean.Diffusion.qSampleAt built.alphaBars[index] cleanImage noise
      let restored ← TorchLean.Diffusion.ImageDDIM.sample 1e-12 built.alphaBars
        (Diffusion.conditionedPredictor trained.trained.predict) noisy (start := some index)
      let noisyError := meanSquare (noisy - cleanImage)
      let restoredError := meanSquare (restored - cleanImage)
      expect s!"diffusion: DDIM restored the image to a mean squared error of {restoredError}, \
        the noisy image is at {noisyError}" (restoredError < noisyError / 4)
      IO.println s!"  diffusion: loss {before} -> {after} in {diffusionSteps} steps, held out \
        at most {heldOut}; DDIM restores the image to {restoredError} from {noisyError}"
      let host := trained.curve.steps.zip curve
      pure [do
        let device ← trainDiffusion .cuda cudaSteps
        let deviceCurve := device.curve.steps.zip (device.curve.values "loss")
        let common := deviceCurve.filterMap fun (step, d) =>
          (host.find? (·.1 == step)).map fun (_, h) => (step, h, d)
        expect s!"diffusion on CUDA: {common.size} curve points shared with the host, expected 3"
          (common.size == 3)
        for (step, h, d) in common do
          expect s!"diffusion on CUDA: loss {d} after {step} updates, {h} on the host"
            (Float.abs (h - d) ≤ 1e-3 * (1 + Float.abs h))
        IO.println s!"  diffusion on CUDA: losses {common.map (·.2.2)} after 0, 8 and 16 updates, \
          host {common.map (·.2.1)}"] }

/--
`autoencoder` learns its task on the host in 300 updates. It starts near the logistic function's
`1/2` everywhere, a mean squared error near `1/16`; the threshold `1e-3` is a root mean squared
error of `0.03`, and every coordinate must be within `0.1` of its level, nearer it than the other
level `1/2` away.

The CUDA check runs the same training on CUDA, from the same initial parameters, and compares its
losses with the host run's before the first update, after `cudaSteps` updates and after the last,
within `1e-3 · max 1 |host|`: both run in binary32 and differ only in the order of the CUDA
reductions.
-/
def checks : List Check :=
  [ { name := "learning"
      run := do
        let autoencoder ← trainAutoencoder .cpu
        expectLearned "autoencoder on four vectors" autoencoder steps 1e-3
        expectReconstructed "autoencoder" autoencoder.session patterns 0.1
        pure [do expectSameRun "autoencoder" autoencoder (← trainAutoencoder .cuda) 1e-3] },
    .host "diffusion predictor" checkPredictorExact,
    checkDiffusion ]

end TorchLeanTest.Examples.Generative
