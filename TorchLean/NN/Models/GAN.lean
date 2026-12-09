/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Ops.Pure
public import TorchLean.Tensor.Layers.Loss

/-!
# Generative adversarial network (GAN) spec

A small, total GAN interface:

- the generator maps latent noise to synthetic observations,
- the discriminator maps observations to scalar "realness" scores, and
- the default objective is least-squares GAN (LSGAN), written with the MSE loss specs.

LSGAN is the default because its losses are defined at every score. Classical logistic GAN losses
can be built on the same `GAN` record, but their `log` terms need scores strictly between 0 and 1.

The two losses are the 0-1 coding of Mao et al., eq. (9), written by hand: fake label `a = 0`,
real label `b = 1` and generator target `c = 1`. Two choices differ from the paper. Each term
compares one scalar score with its label, so the expectations in eq. (9) are left to the caller.
And we drop the factor `1/2` in front of each term. For a fake score of `0.5` the generator loss
is `0.25` here and `0.125` in eq. (9). A constant factor moves no minimizer. It doubles the
gradients.

References:
- Goodfellow et al. (2014), "Generative Adversarial Nets", NIPS 2014, arXiv:1406.2661, eq. (1).
- Mao et al. (2017), "Least Squares Generative Adversarial Networks", ICCV 2017, arXiv:1611.04076
  (v3), eq. (2) for the a-b-c objective and eq. (9) for the 0-1 coding.

## Implementation status

Each objective is written once, over any interpreter: `discriminatorObjective` and
`generatorObjective` take the networks as maps of references, with any score shape. The spec losses
`discriminatorLoss` and `generatorLoss` run them in the pure interpreter on the maps of a `GAN`
record, and `discriminatorLoss_eq` and `generatorLoss_eq` give their closed forms.
`nn.Generative.generator` and `nn.Generative.discriminator`
(`TorchLean/NN/Models/Generative.lean`) are executable builders. `GAN.ofSequential`
(`TorchLean/NN/Models/GAN/Sequential.lean`) reads two sequential models at their states as a
`GAN` record, and `discriminatorProgram` and `generatorProgram` there run the two objectives over
the models' states as tape programs, which `discriminatorProgram_eq` and `generatorProgram_eq`
prove equal to `discriminatorLoss` and `generatorLoss` of `ofSequential`. Over `ℝ`,
`TorchLean/NN/Models/GAN/Loss.lean` proves that `generatorLoss model z` is zero when
the fake score is `realTarget`, and that `discriminatorLoss model xReal z` is zero when the real
score is `realTarget` and the fake score is `fakeTarget`.
-/

@[expose] public section

namespace TorchLean
variable {α : Type} [Storage α]
variable {latent obs : Shape}

/-- Pair of generator and discriminator components forming a GAN-style model. -/
structure GAN (α : Type) (latent obs : Shape) [Storage α] where
  /-- Generator `G_θ : z ↦ x_fake`, producing a synthetic observation from latent noise. -/
  generator : Tensor α latent → Tensor α obs
  /-- Discriminator/critic `D_φ : x ↦ score`, represented as a scalar tensor. For LSGAN, scores
  are regressed toward `0` or `1`. -/
  discriminator : Tensor α obs → Tensor α .scalar

open TorchLean.GAN

end TorchLean

namespace TorchLean.GAN
open TorchLean.Tensor
variable {α : Type} [Storage α]
variable {latent obs : Shape}

/-- Discriminator score on a fake sample `G(z)`. -/
def fakeScore (model : GAN α latent obs) (z : Tensor α latent) : Tensor α .scalar :=
  model.discriminator (model.generator z)

/-- Scalar tensor filled with `1`, the LSGAN "real" target. -/
def realTarget [One α] : Tensor α .scalar :=
  Tensor.full (α := α) .scalar (1 : α)

/-- Scalar tensor filled with `0`, the LSGAN "fake" target. -/
def fakeTarget [Zero α] : Tensor α .scalar :=
  Tensor.full (α := α) .scalar (0 : α)

/-- Fake scoring expands to discriminator-after-generator. -/
@[simp] theorem fakeScore_eq
    (model : GAN α latent obs) (z : Tensor α latent) :
    fakeScore model z = model.discriminator (model.generator z) := by
  rfl

variable [Context α]

/-- The LSGAN discriminator objective `MSE(D(real), 1) + MSE(D(fake), 0)` in any interpreter, for a
discriminator `D` with any score shape `score`. Each mean squared error regresses the scores on the
target `1` or `0` of that shape, so with a batch axis in front it is the batch mean. The fake
observation is an argument, so differentiating through this objective reaches the discriminator and
not the generator that produced the fake. -/
def discriminatorObjective {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {score : Shape}
    (discriminator : Ops.Ref (m := m) (α := α) obs → m (Ops.Ref (m := m) (α := α) score))
    (real fake : Ops.Ref (m := m) (α := α) obs) : m (Ops.Ref (m := m) (α := α) .scalar) := do
  let realScore ← discriminator real
  let fakeScore ← discriminator fake
  let one ← Ops.const (m := m) (α := α) (Tensor.full score (1 : α))
  let zero ← Ops.const (m := m) (α := α) (Tensor.full score (0 : α))
  let realLoss ← Ops.apply (m := m) (α := α) (.mseLoss (s := score) .mean) (realScore, one, ())
  let fakeLoss ← Ops.apply (m := m) (α := α) (.mseLoss (s := score) .mean) (fakeScore, zero, ())
  Ops.apply (m := m) (α := α) (.add (s := .scalar)) (realLoss, fakeLoss, ())

/-- The LSGAN generator objective `MSE(D(G(z)), 1)` in any interpreter, for a generator `G` and a
discriminator `D` with any score shape `score`. Differentiating through it reaches both networks;
which one is updated is the caller's choice of parameters. -/
def generatorObjective {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {score : Shape}
    (generator : Ops.Ref (m := m) (α := α) latent → m (Ops.Ref (m := m) (α := α) obs))
    (discriminator : Ops.Ref (m := m) (α := α) obs → m (Ops.Ref (m := m) (α := α) score))
    (z : Ops.Ref (m := m) (α := α) latent) : m (Ops.Ref (m := m) (α := α) .scalar) := do
  let fakeScore ← discriminator (← generator z)
  let one ← Ops.const (m := m) (α := α) (Tensor.full score (1 : α))
  Ops.apply (m := m) (α := α) (.mseLoss (s := score) .mean) (fakeScore, one, ())

/-- Least-squares discriminator loss `MSE(D(x_real), 1) + MSE(D(G(z)), 0)`:
`discriminatorObjective` in the pure interpreter at the real observation and the generated one. -/
def discriminatorLoss
    (model : GAN α latent obs) (xReal : Tensor α obs)
    (z : Tensor α latent) : α :=
  Tensor.item (discriminatorObjective (m := Id) (α := α) (fun x => pure (model.discriminator x))
    xReal (model.generator z))

/-- Least-squares generator loss `MSE(D(G(z)), 1)`: `generatorObjective` in the pure interpreter. -/
def generatorLoss
    (model : GAN α latent obs) (z : Tensor α latent) : α :=
  Tensor.item (generatorObjective (m := Id) (α := α) (fun z => pure (model.generator z))
    (fun x => pure (model.discriminator x)) z)

/--
The LSGAN discriminator objective is the sum of real and fake score-regression terms.

The first term pushes $D(x_{\mathrm{real}})$ toward $1$ and the second pushes $D(G(z))$ toward
$0$. As a simp lemma it lets examples and proof files rewrite the loss into the two terms without
unfolding the pure interpreter by hand.
-/
@[simp] theorem discriminatorLoss_eq
    (model : GAN α latent obs) (xReal : Tensor α obs) (z : Tensor α latent) :
    discriminatorLoss model xReal z =
      Tensor.mseLoss (shape := .scalar) (model.discriminator xReal) (realTarget (α := α)) +
        Tensor.mseLoss (shape := .scalar) (fakeScore model z) (fakeTarget (α := α)) := by
  show Tensor.item (Tensor.scalar (α := α) _ + Tensor.scalar (α := α) _) = _
  simp only [Tensor.item, Tensor.add_apply, Tensor.scalar, Tensor.get_ofCoordFn]
  rfl

/-- The LSGAN generator objective is the score-regression term of the fake score on the real
target `1`. -/
@[simp] theorem generatorLoss_eq (model : GAN α latent obs) (z : Tensor α latent) :
    generatorLoss model z =
      Tensor.mseLoss (shape := .scalar) (fakeScore model z) (realTarget (α := α)) :=
  Tensor.item_scalar _

end TorchLean.GAN
