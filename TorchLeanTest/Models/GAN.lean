/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.GAN.Sequential
public import TorchLean.NN.Models.Generative
public import TorchLeanTest.Harness

/-!
# A GAN learns eight clustered points

`check.trainGAN` alternates the two LSGAN objectives of `TorchLean.GAN`, each in its own
`nn.ObjectiveModule`: a discriminator step (`GAN.discriminatorProgram`) on eight real points and
the generator's batch, then a generator step (`GAN.generatorProgram`) through the discriminator's
state after that step, which the generator's module reads as an input and does not update. Both
are full-batch Adam at the learning rate `0.005` with `β₁ = 1/2`, as in DCGAN, in binary64. The
generator `2 → 8 → 8 → 4` and the discriminator `4 → 8 → 8 → 1` are `nn.Generative.generator` and
`nn.Generative.discriminator` on a batch of eight, from the seeds 1 and 2.

`check` runs 400 steps on the CPU. The generated batch starts at a mean squared distance of
`7.38` from the center of the real points; the two players then oscillate around the LSGAN
equilibrium, where the discriminator scores both batches `1/2`. The mean of the distances after
the last 100 steps, `0.109` in this run, must be below half of the initial distance and below
`0.2`.

Its CUDA check runs the first five steps on CUDA, from the same initial states, and every loss and
distance must be within `1e-9` relative (absolute below one) of the CPU run's. The device's
products and reductions add in their own order, so each step differs in the last bits, about
`1e-16` relative.
-/

@[expose] public section

namespace TorchLeanTest.Models.GAN
open TorchLean
open TorchLeanTest.Harness (Check expect)

/-- The value `((37 k + phase) mod 101 - 50) / 64`, in `[-50/64, 50/64]`. -/
def patternValue (phase k : Nat) : Float :=
  (((k * 37 + phase) % 101).toFloat - 50) / 64

/-- The center of the real points. -/
def center : Array Float := #[1.0, -1.0, 0.5, 2.0]

/-- Eight real points within `0.1` of `center` in each coordinate, one per row. -/
def check.trainGAN.realBatch : Tensor Float [8, 4] :=
  Tensor.ofFlatFn fun i => center[i.val % 4]! + patternValue 17 i.val / 8

/-- Eight latent codes, one per row. -/
def check.trainGAN.codeBatch : Tensor Float [8, 2] :=
  Tensor.ofFlatFn fun i => patternValue 19 i.val

/-- The widths of the two players. -/
def config : nn.Generative.Config := { dataWidth := 4, hiddenWidth := 8, latentWidth := 2 }

/-- The generator on a batch of eight, from the seed 1. -/
def check.trainGAN.generator : nn.Sequential [8, 2] [8, 4] :=
  nn.build 1 (nn.Generative.generator config (batchShape := [8]))

/-- The discriminator on a batch of eight, from the seed 2. -/
def check.trainGAN.discriminator : nn.Sequential [8, 4] [8, 1] :=
  nn.build 2 (nn.Generative.discriminator config (batchShape := [8]))

/-- The losses of an alternating run and the distances of the generated batch to `center`. -/
structure GANRun where
  /-- The discriminator loss at each discriminator step. -/
  discriminator : Array Float
  /-- The generator loss at each generator step. -/
  generator : Array Float
  /-- The mean over the rows of `‖G(z) - center‖²`, before the first step and after each one. -/
  distance : Array Float

/-- The mean over the rows of `generated` of the squared distance to `center`. -/
def check.trainGAN.distanceToCenter (generated : Tensor Float [8, 4]) : Float :=
  let entries := generated.toArray
  ((List.range 32).foldl (fun total i =>
    let d := entries[i]! - center[i % 4]!
    total + d * d) 0) / 8

/-- `steps` alternating steps of the module docstring on `device`. -/
def check.trainGAN (device : Backend.Device) (steps : Nat) : IO GANRun := do
  let runtime : Session.Config := { backend := .maintained device }
  let discriminatorModule ← nn.ObjectiveModule.create (α := Float) (β := Float)
    (stateShapes := nn.Sequential.stateShapes trainGAN.discriminator)
    (inputShapes := [[8, 4], [8, 4]])
    (runtime := runtime) (loss := GAN.discriminatorProgram trainGAN.discriminator)
    (initState := nn.Sequential.initState trainGAN.discriminator)
  let generatorModule ← nn.ObjectiveModule.create (α := Float) (β := Float)
    (stateShapes := nn.Sequential.stateShapes trainGAN.generator)
    (inputShapes := nn.Sequential.stateShapes trainGAN.discriminator ++ [[8, 2]])
    (runtime := runtime) (loss := GAN.generatorProgram trainGAN.generator trainGAN.discriminator)
    (initState := nn.Sequential.initState trainGAN.generator)
  let adam := fun (shapes : List Shape) => optim.Optimizer.adam (α := Float) (paramShapes := shapes)
    { lr := 0.005, betas := (0.5, 0.999), eps := 1e-8 }
  let discriminatorOptimizer := adam (nn.Sequential.stateShapes trainGAN.discriminator)
  let generatorOptimizer := adam (nn.Sequential.stateShapes trainGAN.generator)
  let mut discriminatorState ← discriminatorModule.initOptimizer discriminatorOptimizer
  let mut generatorState ← generatorModule.initOptimizer generatorOptimizer
  let generate := fun state =>
    nn.Sequential.forwardState (m := Id) trainGAN.generator .eval state trainGAN.codeBatch
  let mut run : GANRun :=
    { discriminator := #[], generator := #[]
      distance := #[trainGAN.distanceToCenter (generate (← generatorModule.state))] }
  for _ in [0:steps] do
    let fake := generate (← generatorModule.state)
    let (next, discriminatorLoss) ← discriminatorModule.step discriminatorOptimizer
      discriminatorState (Pack.pair trainGAN.realBatch fake) .nil (loss := true)
    discriminatorState := next
    let (next, generatorLoss) ← generatorModule.step generatorOptimizer generatorState
      (Pack.append (← discriminatorModule.state) (.cons trainGAN.codeBatch .nil)) .nil
      (loss := true)
    generatorState := next
    run := { run with
      discriminator := run.discriminator.push discriminatorLoss.item
      generator := run.generator.push generatorLoss.item
      distance :=
        run.distance.push (trainGAN.distanceToCenter (generate (← generatorModule.state))) }
  pure run

/-- Fail unless `actual` has the size of `expected` and every entry is within `1e-9` relative
(absolute below one) of the entry of `expected` at the same index, under `label`. -/
def check.expectSameValues (label : String) (actual expected : Array Float) : IO Unit := do
  expect s!"{label}: {actual.size} values, expected {expected.size}" (actual.size == expected.size)
  for k in [0:actual.size] do
    expect s!"{label}: value {k} is {actual[k]!} on CUDA and {expected[k]!} on the CPU"
      (Float.abs (actual[k]! - expected[k]!) ≤ 1e-9 * max 1 (Float.abs expected[k]!))

/-- The learning check of the module docstring on the CPU, and the comparison of the first five
steps on CUDA as its CUDA check. -/
def check : Check :=
  { name := "Models.GAN.run"
    run := do
      let run ← check.trainGAN .cpu 400
      let initial := run.distance[0]!
      let last := run.distance.extract (run.distance.size - 100) run.distance.size
      let settled := last.foldl (· + ·) 0 / 100
      expect s!"GAN: distance to the center of the real points {initial} at the start, {settled} \
        over the last 100 steps, expected below {initial / 2} and 0.2"
        (settled < initial / 2 && settled < 0.2)
      IO.println s!"  GAN: distance to the center of the real points {initial} -> {settled}"
      pure [do
        let cuda ← check.trainGAN .cuda 5
        check.expectSameValues "GAN discriminator losses" cuda.discriminator
          (run.discriminator.extract 0 5)
        check.expectSameValues "GAN generator losses" cuda.generator (run.generator.extract 0 5)
        check.expectSameValues "GAN distances" cuda.distance (run.distance.extract 0 6)] }

end TorchLeanTest.Models.GAN
