/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.GAN
public import TorchLean.NN.Ops.Pure
public import TorchLean.NN.Sequential

/-!
# A GAN from two sequential models

`GAN.ofSequential` reads a generator `nn.Sequential latent obs` and a discriminator
`nn.Sequential obs .scalar`, at given states, as a `GAN` record whose two maps are the pure meanings
of the models (`nn.Sequential.forwardState` at `Id`). `nn.Generative.generator` without a batch
axis is such a generator, and `nn.Generative.discriminator` followed by a reshape of its one-entry
score to a scalar such a discriminator.

The two LSGAN objectives of the spec, `GAN.discriminatorObjective` and `GAN.generatorObjective`,
also run over the models' states as differentiable programs, so a trainer takes their gradients on
the tape. They accept a discriminator with any score shape `score` and regress its scores on the
targets `1` and `0` of that shape. With a batch axis in front, `score` is `batch ++ [1]` and the
mean squared errors average over the batch, so each program is the batch mean of the losses of the
spec.

* `discriminatorProgram` runs over the discriminator's state, a real observation and a generated
  one. The generated observation is an input, so the discriminator's update leaves the generator
  alone.
* `generatorProgram` runs over the generator's state, then the discriminator's state and the
  latent code. A trainer that holds the generator's state as its parameters and passes the
  discriminator's state as an input updates the generator alone, while the gradient still flows
  through the discriminator to the generated observation: PyTorch's `opt_G.step()` after
  `loss_G.backward()` with the discriminator frozen.

`discriminatorProgram_eq` and `generatorProgram_eq` prove that the pure interpreter evaluates the
two programs on scalar scores to `GAN.discriminatorLoss` and `GAN.generatorLoss` of
`ofSequential`, so a trainer descends the losses of the spec.
-/

@[expose] public section

namespace TorchLean.GAN

open TorchLean.Tensor

variable {latent obs score : Shape}

/-- The GAN whose generator is `generator` at `generatorState` and whose discriminator is
`discriminator` at `discriminatorState`, both in evaluation mode. -/
def ofSequential {α : Type} [Storage α] [Context α]
    (generator : nn.Sequential latent obs) (discriminator : nn.Sequential obs .scalar)
    (generatorState : TensorPack α (nn.Sequential.stateShapes generator))
    (discriminatorState : TensorPack α (nn.Sequential.stateShapes discriminator)) :
    GAN α latent obs where
  generator z := nn.Sequential.forwardState (m := Id) generator .eval generatorState z
  discriminator x := nn.Sequential.forwardState (m := Id) discriminator .eval discriminatorState x

/-- `GAN.discriminatorObjective` of `discriminator` over its state followed by a real observation
and a generated one. -/
def discriminatorProgram (discriminator : nn.Sequential obs score) :
    ∀ {α : Type}, [Storage α] → [Context α] →
      Program α (nn.Sequential.stateShapes discriminator ++ [obs, obs]) [] :=
  fun {α} _ _ {m} _ _ =>
    CurriedRef.curry (Ref := fun s => Ops.Ref (m := m) (α := α) s)
      (ss := nn.Sequential.stateShapes discriminator ++ [obs, obs])
      (β := m (Ops.Ref (m := m) (α := α) [])) fun arguments =>
        let (state, observations) :=
          Pack.split (F := fun s => Ops.Ref (m := m) (α := α) s)
            (ss₁ := nn.Sequential.stateShapes discriminator) (ss₂ := [obs, obs]) arguments
        let (real, fake) := match observations with
          | .cons real (.cons fake .nil) => (real, fake)
        discriminatorObjective (nn.Sequential.forwardState discriminator .eval state) real fake

/-- `GAN.generatorObjective` of `generator` and `discriminator` over the state of `generator`, then
the state of `discriminator` and the latent code `z`. -/
def generatorProgram (generator : nn.Sequential latent obs)
    (discriminator : nn.Sequential obs score) :
    ∀ {α : Type}, [Storage α] → [Context α] →
      Program α (nn.Sequential.stateShapes generator ++
        (nn.Sequential.stateShapes discriminator ++ [latent])) [] :=
  fun {α} _ _ {m} _ _ =>
    CurriedRef.curry (Ref := fun s => Ops.Ref (m := m) (α := α) s)
      (ss := nn.Sequential.stateShapes generator ++
        (nn.Sequential.stateShapes discriminator ++ [latent]))
      (β := m (Ops.Ref (m := m) (α := α) [])) fun arguments =>
        let (generatorState, rest) :=
          Pack.split (F := fun s => Ops.Ref (m := m) (α := α) s)
            (ss₁ := nn.Sequential.stateShapes generator)
            (ss₂ := nn.Sequential.stateShapes discriminator ++ [latent]) arguments
        let (discriminatorState, code) :=
          Pack.split (F := fun s => Ops.Ref (m := m) (α := α) s)
            (ss₁ := nn.Sequential.stateShapes discriminator) (ss₂ := [latent]) rest
        let z := match code with
          | .cons z .nil => z
        generatorObjective (nn.Sequential.forwardState generator .eval generatorState)
          (nn.Sequential.forwardState discriminator .eval discriminatorState) z

variable {α : Type} [Storage α] [Context α]

/-- The pure interpreter evaluates `discriminatorProgram` at the discriminator's state, a real
observation `xReal` and the generator's output at `z` to the LSGAN discriminator loss of
`ofSequential`. -/
theorem discriminatorProgram_eq (generator : nn.Sequential latent obs)
    (discriminator : nn.Sequential obs .scalar)
    (generatorState : TensorPack α (nn.Sequential.stateShapes generator))
    (discriminatorState : TensorPack α (nn.Sequential.stateShapes discriminator))
    (xReal : Tensor α obs) (z : Tensor α latent) :
    Tensor.item (CurriedRef.uncurry (Ref := fun s => Tensor α s)
      (ss := nn.Sequential.stateShapes discriminator ++ [obs, obs]) (β := Id (Tensor α []))
      (discriminatorProgram discriminator (α := α) (m := Id))
      (Pack.append discriminatorState
        (Pack.pair xReal
          (nn.Sequential.forwardState (m := Id) generator .eval generatorState z)))) =
    discriminatorLoss (ofSequential generator discriminator generatorState discriminatorState)
      xReal z := by
  simp only [discriminatorProgram, CurriedRef.uncurry_curry, Pack.split_append]
  rfl

/-- The pure interpreter evaluates `generatorProgram` at the generator's state, the
discriminator's state and a latent code `z` to the LSGAN generator loss of `ofSequential`. -/
theorem generatorProgram_eq (generator : nn.Sequential latent obs)
    (discriminator : nn.Sequential obs .scalar)
    (generatorState : TensorPack α (nn.Sequential.stateShapes generator))
    (discriminatorState : TensorPack α (nn.Sequential.stateShapes discriminator))
    (z : Tensor α latent) :
    Tensor.item (CurriedRef.uncurry (Ref := fun s => Tensor α s)
      (ss := nn.Sequential.stateShapes generator ++
        (nn.Sequential.stateShapes discriminator ++ [latent])) (β := Id (Tensor α []))
      (generatorProgram generator discriminator (α := α) (m := Id))
      (Pack.append generatorState (Pack.append discriminatorState (.cons z .nil)))) =
    generatorLoss (ofSequential generator discriminator generatorState discriminatorState) z := by
  simp only [generatorProgram, CurriedRef.uncurry_curry, Pack.split_append]
  rfl

end TorchLean.GAN
