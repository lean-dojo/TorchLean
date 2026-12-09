import VersoManual
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.CLI.Training.Command
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.ResNet
import TorchLean.NN.Models.UNet
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.Generative
import TorchLean.NN.Models.FNO
import TorchLean.NN.Models.PPO
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.RL.PPO.ActorCritic
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Text.GPT2BPE
import TorchLean.NN.Text.Generation
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
import TorchLean.NN.Data.Image
import TorchLean.NN.Models.Diffusion.Schedule
import TorchLean.NN.Models.Diffusion.ForwardProcess
import TorchLean.NN.Models.Diffusion.Loss
import TorchLean.NN.Models.Diffusion.ImageDDIM.Training
import TorchLean.NN.Models.VAE
import TorchLean.NN.Models.VQVAE
import TorchLean.NN.Models.VAE.Elbo
import TorchLean.NN.Models.VQVAE.Loss
import TorchLean.NN.Models.GAN.Loss
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean Backend.Device
open Diffusion
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: diffusion, autoencoders, VAEs, VQ-VAEs, GANs and masked autoencoding. -/

#doc (Manual) "Generative Models" =>
%%%
tag := "generative-models"
%%%

A generative model learns a distribution instead of a function from inputs to labels: given samples
from a data distribution $`p_{\mathrm{data}}` on an observation space, it should produce new
samples from (an approximation of) that distribution. The methods on this page differ in where the
randomness enters and in what the network is trained to predict.

- *Diffusion models* {Informal.citep ddpm2020}[] fix a Markov chain that gradually adds Gaussian
  noise to the data, $`q(x_t\mid x_{t-1})=\mathcal N(\sqrt{1-\beta_t}\,x_{t-1},\beta_tI)`, and
  train a network to predict the added noise. Sampling runs the chain backwards from pure noise,
  using the network at every step; DDIM {Informal.citep ddim2021}[] replaces the random reverse
  steps by a deterministic sampler that uses the same trained network.
- *Latent-variable models* encode an observation $`x` into a smaller representation $`z` and
  decode it again. A variational autoencoder {Informal.citep vae2014}[] puts a prior $`p(z)` and an
  approximate posterior $`q_\phi(z\mid x)` on a continuous latent and maximizes a lower bound on
  the likelihood; a VQ-VAE {Informal.citep vqvae2017}[] uses a discrete latent drawn from a
  learned codebook.
- *Adversarial models* train a generator against a discriminator and never write down a
  likelihood. TorchLean uses the least-squares objective of {Informal.citet lsgan2017}[].
- *Masked autoencoding* {Informal.citep mae2022}[] hides part of each input and trains a model to
  reconstruct it. It is a self-supervised objective rather than a sampler, and it appears here
  because its loss is a reconstruction loss, like the autoencoders'.

For each method we give the objective, the TorchLean definitions that compute it, small
evaluations that can be checked by hand, and the theorems we have: the recursion of the cumulative
schedule, the Lipschitz bound for an Euler sampler step, nonnegativity of the VAE's KL term and its
equality case, existence of a nearest code in a VQ-VAE codebook, and the discriminator loss at
perfect scores. Every random quantity (diffusion noise, reparameterization noise, the choice of
code) is an argument of the functions involved, so the arithmetic can be studied separately from
the random number generator. The command-line and PyTorch transcripts are separate runs and show
the commands that produced them.

# Implementation Layers

The code is organized in three layers. Apart from the commands and `TorchLean/NN/Latent.lean`,
their modules are in `TorchLean/NN/Models`, and the table gives paths relative to it. The module,
not the directory, separates the code a command runs from the definitions a theorem is about:

:::table +header
*
  * Layer
  * Location
  * Contents
*
  * runnable API
  * `Generative.lean`, `Diffusion/NoisePredictor.lean`, and `TorchLeanExamples/Models/Generative`
  * runtime constructors and helpers for schedules, training samples, and denoiser architectures
*
  * executable spec
  * `Diffusion.lean`, `Diffusion/Schedule.lean`, `Diffusion/ForwardProcess.lean`,
    `Diffusion/ReverseDDPM.lean`, `Diffusion/PFODE.lean`, `Diffusion/ImageDDIM.lean`,
    `Diffusion/Loss.lean`, `VAE.lean`, `VQVAE.lean`, `GAN.lean`, and `TorchLean/NN/Latent.lean`
  * scalar-parametric model definitions, total and side-effect free
*
  * theory
  * `Diffusion/Samplers.lean`, `Diffusion/ImageDDIM/Training.lean`,
    `Diffusion/ForwardProcess/Gaussian.lean`, `VAE/Elbo.lean`, `VQVAE/Loss.lean`, `GAN/Loss.lean`,
    and `GAN/Sequential.lean`
  * theorems, in Mathlib's vocabulary, about the spec-layer or real-valued objects
:::

Spec-layer functions are executable, and most evaluations below call them at `Float`. Relating
those values to a training run requires matching the definitions and the scalar arithmetic, and
then accounting for any implementation refinement.

# Noise Schedules

A diffusion model is defined by its variance schedule before any network is involved. Let
$`\beta_t` be the per-step variance, $`\alpha_t=1-\beta_t`, and

$$`\bar\alpha_t=\prod_{s=0}^{t}\alpha_s.`

The noisy state at step $`t` multiplies the clean signal by $`\sqrt{\bar\alpha_t}` and the noise by
$`\sqrt{1-\bar\alpha_t}` (the closed form is in the forward-noising section below). The squares of
the two multipliers add to one, so when the clean data and the independent noise both have unit
variance, so does every noisy state; this is why such schedules are called variance-preserving.
The statement is about variances, not about the magnitude of individual pixels or of a particular
noise tensor. The decreasing coefficients $`\bar\alpha_t` measure how much of the signal is left.

The runnable layer computes the cumulative coefficients in one pass:

```lean (name := genAlphaBars)
-- Five variances give five noisy-state coefficients in the
-- runnable convention.
#eval (Schedule.linear 5 0.1 0.5).map
  (fun s => s.alphaBars)
```
```leanOutput genAlphaBars
Except.ok [0.900000, 0.720000, 0.504000, 0.302400, 0.151200]
```

The betas are $`0.1,0.2,0.3,0.4,0.5`, so the coefficients are the running products $`0.9`,
$`0.9\cdot 0.8`, $`0.9\cdot 0.8\cdot 0.7`, and so on, down to a signal multiplier of
$`\sqrt{0.1512}` at the last step. PyTorch writes the same computation with `cumprod`
{Informal.citep pytorch2019}[]:

```
betas = torch.linspace(0.1, 0.5, 5)
print(torch.cumprod(1.0 - betas, 0).tolist())
```

```
[0.8999999761581421, 0.7199999690055847, 0.5040000081062317,
 0.30239999294281006, 0.15119999647140503]
```

The two agree to the precision each side prints; the Lean values are computed in `Float`
(binary64) and the PyTorch transcript in binary32.

For a variance-preserving process the cumulative coefficients must lie in $`[0,1]` and must not
increase. TorchLean's diffusion code guards its square roots with `sqrtNonneg` from
{src "TorchLean/NN/Models/Diffusion.lean"}[the spec], which applies `max x 0` first and is called
by the runnable noising and DDIM steps. A negative finite argument therefore becomes zero before
the square root is taken (a property of the guard, not of native `Float.sqrt`). Clamping alone
would hide an invalid schedule, so the runnable constructor also validates the coefficients:

```lean (name := genSchedErrors)
-- A negative variance, and coefficients that increase.
#eval (Schedule.linear 5 (-0.5) 0.5).map
  (fun s => s.alphaBars)

#eval (Schedule.create
    ([0.5, 0.9] : Tensor Float [2])).map
  (fun s => s.alphaBars)
```
```leanOutput genSchedErrors
Except.error "Diffusion.Schedule: beta start must be in [0, 1)"
```
```leanOutput genSchedErrors
Except.error "Diffusion.Schedule: cumulative coefficients must be nonincreasing"
```

`Schedule` has a private constructor, so every value of the type has passed the validation of a
public constructor. Downstream functions keep their local numerical guards anyway, including the
clamped square-root arguments and the guarded division in DDIM.

Timesteps cycle, so a training loop can pass its own step counter without reducing it, and the
normalized time fed to the network's time channel is derived from the same index:

```lean (name := genSchedUse)
-- The training counter cycles through the schedule.
#eval show IO Unit from do
  let sched ← IO.ofExcept
    (Schedule.linear 5 0.1 0.5)
  IO.println s!"alphaBar 2  = {sched.alphaBar 2}"
  let time : Float := ImageDDIM.timeOfIndex (sched.index 2)
  IO.println s!"time 2      = {time}"
  IO.println s!"index 7     = {sched.index 7}"
  IO.println s!"alphaBar 7  = {sched.alphaBar 7}"
```
```leanOutput genSchedUse
alphaBar 2  = 0.504000
time 2      = 0.500000
index 7     = 2
alphaBar 7  = 0.504000
```

Step seven reuses timestep two because $`7 \bmod 5 = 2`, so the step can be a global counter and a
run with `--steps 1000` and `--T 20` is well defined.

## Schedule Indexing Conventions

The spec layer indexes the schedule differently, which shows when the per-step variances and the
cumulative coefficients are printed together:

```lean (name := genSpecSched)
-- Index zero is the clean state.
def genSched : VPSchedule Float 4 :=
  VPSchedule.linear 4 0.1 0.5

#eval genSched.betas

#eval (List.finRange 5).map genSched.alphaBar
```
```leanOutput genSpecSched
[0.100000, 0.233333, 0.366667, 0.500000]
```
```leanOutput genSpecSched
[1.000000, 0.900000, 0.690000, 0.437000, 0.218500]
```

Four betas give five cumulative coefficients, because the spec sets $`\bar\alpha_0=1` for the
clean state and $`\bar\alpha_{t+1}=\bar\alpha_t\alpha_t` (a product over $`s<t`). The runnable
table holds only the noisy states, with entry $`t` the product over $`s\le t`, so its first entry
is already $`1-\beta_0`. Both layers read the same table in the same way. In
{src "TorchLean/NN/Models/Diffusion/Schedule.lean"}[`Schedule.lean`], `VPSchedule.noisyAlphaBars`
computes the table with one `cumprod` of the $`\alpha_t`, and `stateAlphaBar` reads state $`t` of
a table, with $`\bar\alpha_0=1` in front. `VPSchedule.alphaBar`, the image sampler and the
runnable `Schedule.alphaBar` (at the noisy state of its cyclic training index) all read their
coefficients through it, and `VPSchedule.alphaBar_succ` proves the recursion. The index shift is
in that single lookup instead of being a convention every caller has to remember.

The correspondence between the layers starts from matching coefficient tables. The runnable
`Schedule.linear` validates the endpoints and then stores the `noisyAlphaBars` of
`VPSchedule.linear`, so a one-step schedule has $`\beta_0=\beta_{\mathrm{start}}` in both layers.
A schedule loaded with `Schedule.create` is related to a spec schedule only through its table.

# Forward Noising

Composing the Gaussian transitions $`q(x_t\mid x_{t-1})` gives a closed form for the noisy state
at any timestep, so the forward process can jump there in one step {Informal.citep ddpm2020}[]:

$$`x_t
=\sqrt{\bar\alpha_t}\,x_0
+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).`

We use `Diffusion.trainingSample` for both cases: give it a seed to draw reproducible noise, or pass
`noise := ...` to use a tensor we already have. The training sample pairs the noised image (with
its time channel attached) against the noise that produced it:

```lean (name := genForward)
-- A one-channel image of two pixels.
def genClean : Tensor Float [1, 1, 2] := [[[0.5, -0.25]]]
def genNoise : Tensor Float [1, 1, 2] := [[[1.0, -1.0]]]

#eval show IO Unit from do
  let sched ← IO.ofExcept
    (Schedule.linear 5 0.1 0.5)
  let sample :=
    Diffusion.trainingSample [1]
      ([2] : Tensor Nat [1]) sched genClean 2
      (noise := genNoise)
  IO.println s!"input  = {sample.input}"
  IO.println s!"target = {sample.target}"
```
```leanOutput genForward
input  = [[[1.059237, -0.881755], [0.500000, 0.500000]]]
target = [[[1.000000, -1.000000]]]
```

The input is a one-image batch with two channels over a row of two pixels. The first channel is
$`x_2`, and the second is the constant $`0.5`, the normalized timestep broadcast across the pixels.
The target is the noise itself: this is epsilon prediction, in which the network is trained to
recover $`\epsilon` rather than the clean image.

For the first pixel, $`\bar\alpha_2=0.504`, the clean-image contribution is
$`\sqrt{0.504}\cdot0.5\approx0.354965` and the noise contribution is
$`\sqrt{0.496}\cdot1\approx0.704273`. Their sum, before rounding for display, is approximately
$`1.059237`. PyTorch gives the same two entries:

```
# The two noisy pixel values, without the time channel.
x0 = torch.tensor([0.5, -0.25])
eps = torch.tensor([1.0, -1.0])
a = torch.tensor(0.504)
print((a.sqrt() * x0 + (1 - a).sqrt() * eps).tolist())
```

```
[1.0592373609542847, -0.8817553520202637]
```

A separate function appends the time channel, which is why the denoiser input has one channel more
than the data:

```lean (name := genTimeChannel)
#eval Diffusion.appendTimeChannel [1]
  ([2] : Tensor Nat [1]) genClean 0.5
```
```leanOutput genTimeChannel
[[[0.500000, -0.250000], [0.500000, 0.500000]]]
```

For batch $`B`, data channels $`C`, and spatial extent $`S`, the denoiser contract is therefore

$$`B\times(C+1)\times S
\longrightarrow
B\times C\times S.`

The builders in
{src "TorchLean/NN/Models/Diffusion/NoisePredictor.lean"}[
`TorchLean/NN/Models/Diffusion/NoisePredictor.lean`] are indexed by the configuration, so
`genConf.inputShape [1]` and `genConf.outputShape [1]` below compute this contract from the same
configuration that builds the network.

The time channel carries information that the noisy pixels don't determine. The same observed value
can come from a dark clean pixel with little noise or from a brighter pixel with a larger negative
perturbation, and conditioning on the noise level lets one network learn different corrections
for the two cases. Because the time is repeated at every spatial position, ordinary convolutions
see it next to every image patch. The target contains only the injected noise, not the time
channel.

## Seeded Noise Generation

`normalNoise` takes a seed and a step as arguments:

```lean (name := genNoiseKey)
-- The same seed at two steps.
#eval (Diffusion.normalNoise (shape := [4]) 2026 0 :
  Tensor Float [4])

#eval (Diffusion.normalNoise (shape := [4]) 2026 1 :
  Tensor Float [4])
```
```leanOutput genNoiseKey
[-0.371478, 0.424449, -2.588055, -0.399177]
```
```leanOutput genNoiseKey
[-0.711314, -0.448065, 0.971581, 1.495110]
```

The same `(seed, step)` pair always gives the same tensor. Its key is `Random.keyOf seed step`,
which applies `splitmix64` to `seed + step * Random.counterStep` in `UInt64`. Two distinct seeds at
most `10 ^ 5` apart give `splitmix64` the same input only at steps at least `87435955166711`
apart. The two steps above give different tensors, although distinct keys aren't guaranteed to.
Replaying a whole training run also requires its data, configuration, checkpoint state and backend
behavior.

Because the noise can be passed to `Diffusion.trainingSample` directly, the noising formula can be
studied without the generator. The formal Gaussian law of the forward transition, in
`Diffusion/ForwardProcess/Gaussian.lean` and on the page on
{ref "probability-and-gradients"}[probability and gradients], is a statement about measures; no
proof connects that law to the bits the generator produces.

# Reverse Sampling

Deterministic DDIM sampling inverts the closed form of the forward process step by step
{Informal.citep ddim2021}[]. From $`x_t` and a predicted noise $`\widehat\epsilon_t` it estimates
the clean image, applies a postprocessor $`P`, and mixes the estimate with the same predicted noise
at the previous timestep. For coefficients in $`[0,1]`, the runnable step `ImageDDIM.stepFromEps`
computes

$$`d_t=\begin{cases}
\sqrt{\bar\alpha_t}&\text{if }\sqrt{\bar\alpha_t}>\delta,\\
\delta&\text{otherwise},
\end{cases}`

$$`\widehat x_0
=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\widehat\epsilon_t}
       {d_t},`

$$`x_{t-1}
=\sqrt{\bar\alpha_{t-1}}\,P(\widehat x_0)
+\sqrt{1-\bar\alpha_{t-1}}\,\widehat\epsilon_t.`

Here $`\delta` is a floor on the denominator. The runnable example passes $`\delta=10^{-12}`, and
the default postprocessor is $`P(x)=\operatorname{clip}(x,-1,1)`. A custom postprocessor must
return a tensor of the same shape. Postprocessing changes the reconstructed image before the
remixing, while the noise in the second term is the prediction supplied by the caller.
`ImageDDIM.sample` passes the chosen postprocessor and floor to every step, and
`start := some index` starts it from a given schedule entry instead of the last one.

The formula can be tested by supplying the noise that was actually used. Over the reals, with a
positive signal coefficient and an inactive floor, $`\widehat x_0` is exactly $`x_0`. If clipping
also leaves it unchanged, one step from $`t` to a timestep with $`\bar\alpha_{t-1}=1` returns the
original image:

```lean (name := genDdimPrev)
-- The exact noise, then a prediction three times too large.
#eval show IO Unit from do
  let sched ← IO.ofExcept
    (Schedule.linear 5 0.1 0.5)
  let ab := sched.alphaBar 2
  let xt := qSampleAt ab genClean genNoise
  let back := ImageDDIM.stepFromEps 1e-12 1.0 ab xt genNoise
  let bad := Tensor.scale genNoise 3.0
  let saturated := ImageDDIM.stepFromEps 1e-12 1.0 ab xt bad
  IO.println s!"x_2       = {xt}"
  IO.println s!"recovered = {back}"
  IO.println s!"bad eps   = {saturated}"
```
```leanOutput genDdimPrev
x_2       = [[[1.059237, -0.881755]]]
recovered = [[[0.500000, -0.250000]]]
bad eps   = [[[-1.000000, 1.000000]]]
```

The middle line recovers the input to the printed precision. In the last line the oversized noise
prediction drives $`\widehat x_0` outside the data range, and clipping returns the endpoints $`-1`
and $`1`. Clipping bounds the image estimate but doesn't correct the noise prediction: it keeps
large values from propagating through the reverse process, and a saturated output can still be a
sign of a poor denoiser.

Since the destination coefficient here is one, its noise multiplier is zero and the result is the
clipped clean estimate itself. At an intermediate destination the estimate would be mixed with a
nonzero amount of predicted noise. A one-step reconstruction and a full reverse trajectory are
therefore different tests, because the trajectory feeds each sample back into the denoiser at
another noise level.

For images with a different range, another postprocessor can be supplied. With the identity, a
clean estimate of two stays two:

```lean (name := genDdimPostprocess)
#eval ImageDDIM.stepFromEps 1e-8 1.0 1.0
  ([2.0] : Tensor Float [1]) ([0.0] : Tensor Float [1])
  (postprocess := id)
```
```leanOutput genDdimPostprocess
[2.000000]
```

The runnable sampler `ImageDDIM.sample` calls `ImageDDIM.stepFromEps` at every step, so these
evaluations perform the same `Float` operations, in the same order, as the example's sampler. The
step puts no positivity condition on the floor, and a zero or negative floor gives no safe-division
guarantee. The forward-noising theorem in
{src "TorchLean/NN/Models/Diffusion/ImageDDIM/Training.lean"}[the image-DDIM bridge] identifies
the training input, including its appended time channel, when the coefficient tables agree.
Neither the step nor that theorem claims that floating-point cancellation recovers every clean
image exactly.

## The Denominator Floor in the Reverse Loop

An exact noise prediction doesn't by itself guarantee an exact reconstruction. `ImageDDIM.sample`
runs the whole reverse loop and takes the predictor as an argument, so we can pass an oracle that
returns the exact noise and run the four steps of `genSched`. The second run raises the floor
$`\delta` from the runnable $`10^{-12}` to $`0.5`:

```lean (name := genOracle)
-- A fixed denoiser output isolates the sampler arithmetic.
def genFlat : Tensor Float [3] := [0.5, -0.25, 0.0]

def genEps : Tensor Float [3] := [1.0, -1.0, 2.0]

/-- A denoiser that returns the exact noise used for
the forward pass. -/
def genOracleModel : EpsModel Float [3] :=
  { eps := fun _ _ => genEps }

#eval show IO Unit from do
  let xT := qSample genSched genFlat 4 genEps
  let oracle (index : Fin 4) (x : Tensor Float [3]) :
      IO (Tensor Float [3]) :=
    pure (genOracleModel.eps x
      (ImageDDIM.timeOfIndex index))
  let alphaBars := genSched.noisyAlphaBars
  let back ← ImageDDIM.sample 1e-12 alphaBars oracle xT
  let floored ← ImageDDIM.sample 0.5 alphaBars oracle xT
  let loss :=
    epsPredLoss genSched genOracleModel genFlat 2 genEps
  IO.println s!"x_4       = {xT}"
  IO.println s!"recovered = {back}"
  IO.println s!"floor 0.5 = {floored}"
  IO.println s!"loss      = {loss}"
```
```leanOutput genOracle
x_4       = [1.117745, -1.000885, 1.768050]
recovered = [0.500000, -0.250000, 0.000000]
floor 0.5 = [0.467440, -0.233720, 0.000000]
loss      = 0.000000
```

The epsilon-prediction loss in the last line is zero, as it must be for a perfect denoiser. At the
runnable floor the loop returns the data to the printed precision: every square root in this
schedule exceeds $`10^{-12}`, so each step divides by $`\sqrt{\bar\alpha_t}` and the only error is
rounding.

With the floor $`0.5`, the same zero-loss oracle returns $`0.467440` for the original value
$`0.5`. The floor is active at the first step, where
$`\sqrt{\bar\alpha_4}=\sqrt{0.2185}\approx0.467440`. There $`d_4=0.5`, which multiplies the clean
estimate by $`0.467440/0.5\approx0.934880`. The three later square roots exceed the floor, so
each later step reconstructs, from the exact noise, the scaled estimate it receives, and the
shrinkage reaches the output unchanged. In general, when $`0<\sqrt{\bar\alpha_t}\le\delta`, the
floor multiplies that step's estimate, before the clip, by $`\sqrt{\bar\alpha_t}/\delta`.

## Sampler Stability Bounds

The floor example compares two settings of one step. The sampler bounds in
{src "TorchLean/NN/Models/Diffusion/Samplers.lean"}[`Samplers.lean`] instead fix one step map and
bound how far apart it can send two inputs. For an Euler update at a fixed time $`t` with step size
$`\Delta t`, write $`E(x)=x+\Delta t\,f(x,t)`. If the vector field $`f` is $`L`-Lipschitz at that
time, the triangle inequality gives

$$`\begin{aligned}
\|E(x)-E(y)\|_2
&\le \|x-y\|_2+|\Delta t|\,\|f(x,t)-f(y,t)\|_2\\
&\le (1+|\Delta t|L)\|x-y\|_2.
\end{aligned}`

So two inputs at distance $`r` are mapped to points at most $`(1+|\Delta t|L)r` apart.
`eulerStep_l2_lipschitz` proves this bound over the reals for every vector field, time and step
size, with the Lipschitz bound on the vector field at that time as its hypothesis.

For DDIM, `ImageDDIM.stepSystem_contracts_of_step_contracts` assumes a contraction bound for the
image step at one index, with a pure predictor, and carries it over to the `Dynamics.System`
wrapper `ImageDDIM.stepSystem`. It doesn't prove that the step contracts, and it doesn't compose
the changing timesteps of `ImageDDIM.sample`. Applying either result requires a bound for the
particular model and step.

A useful stability estimate also has to show its dependence on the timestep. Even with a uniform
Lipschitz bound on the model, the coefficient multiplying its prediction can grow quickly when the
cumulative signal coefficient is small, so a constant for one well-conditioned timestep doesn't
carry over to the end of a schedule. In the oracle example the prediction is fixed in order to
study the arithmetic; a learned denoiser adds its own input sensitivity, which these hypotheses
have to control.

# Denoiser Architecture

The denoiser is an ordinary TorchLean model that predicts $`\widehat\epsilon`. Its architecture is
described by a configuration, which also computes the input and output shapes, including the extra
time channel:

```lean (name := genConfShapes)
-- RGB data plus one time channel in, three noise channels
-- out.
def genConf : nn.NoisePredictor.Config 2 :=
  { dataChannels := 3
    spatial := [2, 2]
    hiddenChannels := 2
    kernelRadius := ![1, 1] }

#eval (genConf.inputShape [1], genConf.outputShape [1])
```
```leanOutput genConfShapes
([1, 4, 2, 2], [1, 3, 2, 2])
```

Three data channels and one time channel give the four input channels, and the prediction has one
channel for each of the three data channels. A kernel radius of one gives every convolution a
$`3\times3` same-padding kernel, which preserves the pixel grid through each residual branch.

The reusable constructor is
{src "TorchLean/NN/Models/Diffusion/NoisePredictor.lean"}[`nn.NoisePredictor.residual`], and its
parameter list shows six convolutions:

```lean (name := genDenoiserShapes)
abbrev genIn : Shape := genConf.inputShape [1]
abbrev genOut : Shape := genConf.outputShape [1]

def genDenoiser : nn.Builder (nn.Sequential genIn genOut) :=
  nn.NoisePredictor.residual genConf [1]

#eval nn.Sequential.stateShapes (nn.build 7 genDenoiser)
```
```leanOutput genDenoiserShapes (whitespace := lax)
[[2, 4, 3, 3], [2], [2, 2, 3, 3], [2], [2, 2, 3, 3], [2],
 [2, 2, 3, 3], [2], [2, 2, 3, 3], [2], [3, 2, 3, 3], [3]]
```

These are a stem from four channels to two, four hidden convolutions in two residual blocks and an
output convolution back to three channels, each with its bias. None of the shapes depends on the
image size, since a convolution's parameters don't. One forward pass on a constant input gives the
output shape and the initial prediction:

```lean (name := genDenoiserRun)
#eval do
  let m ← nn.Module.instantiate (nn.build 7 genDenoiser)
    { backend := .maintained cpu }
  m.eval
  let out ← m.forward (Tensor.full genIn 0.25)
  IO.println s!"{out}"
```
```leanOutput genDenoiserRun (whitespace := lax)
[[[[0.000689, -0.000936], [0.000979, 0.000871]],
  [[0.000113, 0.001545], [-0.000432, -0.001128]],
  [[-0.000220, -0.001236], [-0.001358, -0.000401]]]]
```

For seed 7 and this constant input every printed prediction is close to zero. That is a property
of this initialization and input; the residual skip connections alone wouldn't explain it.
Training updates the parameters through the same model interface as for the architectures on
{ref "modern-models"}[Modern Models].

The constructor is parameterized by the spatial rank, so one definition serves one, two or three
spatial axes. It has no downsampling, upsampling, multiscale skip concatenation, attention blocks
or learned timestep embeddings, and the example keeps no exponential moving average of the
weights. Comparisons with diffusion systems built on a multiscale U-Net with weight averaging are
limited accordingly.

# Diffusion Training and Sampling

The {src "TorchLeanExamples/Models/Generative/Diffusion.lean"}[`Diffusion` command] trains on
prepared CIFAR-10 arrays or converted $`64\times64` image folders. Its CIFAR branch crops images to
$`4\times4`, which makes it a fast check of `.npy` loading, typed minibatch construction,
optimization and artifact writing.

Prepare CIFAR and run one CPU update:

```terminal
python3 scripts/datasets/download_example_data.py --cifar10

scripts/lake.sh exe torchlean diffusion --device cpu \
  --dataset cifar10 --n-total 1 \
  --steps 1 --hidden-c 2 --T 2 \
  --log /tmp/diffusion-trainlog.json
```

```terminal +output
[TorchLean] arithmetic: native binary32
[TorchLean] device: cpu
diffusion: diffusion trainer (device=cpu)
model:
Sequential: [1, 4, 4, 4] -> [1, 3, 4, 4], layers=7, params=283, state=283
  [0] Conv(rank=2, in=4, out=2): [1, 4, 4, 4] -> [1, 2, 4, 4] params=74 ...
  [1] relu: [1, 2, 4, 4] -> [1, 2, 4, 4] params=0, state=0 []
  [2] Residual: [1, 2, 4, 4] -> [1, 2, 4, 4] params=76 ...
  [3] relu: [1, 2, 4, 4] -> [1, 2, 4, 4] params=0, state=0 []
  [4] Residual: [1, 2, 4, 4] -> [1, 2, 4, 4] params=76 ...
  [5] relu: [1, 2, 4, 4] -> [1, 2, 4, 4] params=0, state=0 []
  [6] Conv(rank=2, in=2, out=3): [1, 2, 4, 4] -> [1, 3, 4, 4] params=57 ...
steps=1 arithmetic=native scalar=Float32 loss=1.041324 -> 1.039106
  wrote TrainLog JSON: /tmp/diffusion-trainlog.json
diffusion: ok
```

Four of those lines end in `...` where the per-layer state shapes were trimmed to fit the page;
they are the shapes printed by the `stateShapes` evaluation above. All other lines are as
recorded.

The input is `[1, 4, 4, 4]` and the output `[1, 3, 4, 4]`: four channels in because of the time
channel, and three out because the target is the noise on the three color channels. The model has
283 parameters. After one optimizer update on one image the loss went from `1.041324` to
`1.039106`, which shows that training changes the objective and says nothing about sample quality.

The JSON log records some settings next to the loss curve. It doesn't contain the dataset, the
complete model state or every setting needed to reproduce the run:

```
{"title": "Diffusion training",
 "steps": [0, 1],
 "series":
 [{"values": [1.04132401943206787109375, 1.03910577297210693359375],
   "name": "loss",
   "color": "#4e79a7"}],
 "notes":
 ["data=cifar10",
  "x=data/real/cifar10/cifar10_train_X.npy",
  "y=data/real/cifar10/cifar10_train_y.npy",
  "nRows=1",
  "dataset=cifar10",
  "device=cpu",
  "lr=0.001000",
  "hiddenChannels=2",
  "T=2",
  "betaStart=0.000100",
  "betaEnd=0.120000"]}
```

The default $`\beta` range, $`10^{-4}` to $`0.12`, has a larger upper variance than the linear
schedule of {Informal.citet ddpm2020}[], which goes from $`10^{-4}` to $`0.02` over a thousand
steps. A short schedule needs larger variances for its terminal distribution to resemble pure
noise, and even these aren't enough in the two-step run above: its final cumulative coefficient is
about 0.88, so terminal noising alone doesn't justify unconditional sampling. The variance range
and the number of diffusion steps have to be chosen together.

Increasing `--T` with `--steps 1` keeps one optimizer update but needs more model evaluations for
the reverse artifacts. Increasing `--hidden-c` with `--T` fixed keeps the schedule and widens the
network. The two changes separate the cost of repeated sampling steps from the cost of each network
evaluation.

The command can write four images, each answering a different question:

- `--reference-ppm` is the clean input, the target of the reconstruction.
- `--noisy-ppm` is that input after forward noising to the chosen timestep.
- `--reconstruct-ppm` is DDIM denoising starting from the noisy image, which shows whether the model
  improves on its input.
- `--sample-ppm` is an unconditional sample from pure noise, which asks the much harder question of
  whether the model has learned the data distribution.

A short CUDA run that writes all four:

```terminal
scripts/lake.sh -R -K cuda=true exe torchlean diffusion --device cuda \
  --dataset cifar10 --n-total 8 \
  --steps 20 --hidden-c 4 --T 20 \
  --reference-ppm /tmp/reference.ppm \
  --noisy-ppm /tmp/noisy.ppm \
  --reconstruct-ppm /tmp/reconstruct.ppm \
  --sample-ppm /tmp/sample.ppm
```

# Autoencoders

A plain autoencoder maps an observation to a latent representation and trains the decoder to
reconstruct the observation from it. It is the deterministic baseline for the VAE, which samples
its latent, and for the VQ-VAE, which selects its latent from a finite codebook:

$$`x
\xrightarrow{\mathrm{encoder}}z
\xrightarrow{\mathrm{decoder}}\widehat x,\qquad
L_{\mathrm{recon}}=\|x-\widehat x\|_2^2.`

The reusable backbone has widths
`dataWidth -> hiddenWidth -> latentWidth -> hiddenWidth -> dataWidth`, with ReLU hidden activations
and an unconstrained output. The runnable CIFAR example appends `nn.op .sigmoid` because its
normalized targets lie in $`[0,1]`; the constructor leaves the output activation to the caller,
since it depends on the data domain.

The batch argument is a `Shape`, and the widths become part of the built model's type:

```lean (name := genAeShapes)
-- Data, latent and score shapes of one configuration.
def genAeConf : nn.Generative.Config :=
  { dataWidth := 16, hiddenWidth := 8, latentWidth := 4 }

#eval (genAeConf.dataShape [1], genAeConf.latentShape [1],
  genAeConf.scoreShape [1])
```
```leanOutput genAeShapes
([1, 16], [1, 4], [1, 1])
```

The runnable
{src "TorchLeanExamples/Models/Generative/Autoencoder.lean"}[`autoencoder` command]
trains this backbone on flattened CIFAR features, so the numbers below come from real `.npy` data:

```terminal
scripts/lake.sh exe torchlean autoencoder --device cpu \
  --steps 2 --n-total 4 --log /tmp/autoencoder-trainlog.json
```

```terminal +output
[TorchLean] arithmetic: native binary32
[TorchLean] device: cpu
autoencoder: CIFAR vector reconstruction (device=cpu)
dataset size = 1
mean_loss(before training) = 0.120622
mean_loss(after training) = 0.119943
  wrote TrainLog JSON: /tmp/autoencoder-trainlog.json
steps=2 arithmetic=native scalar=Float32 loss=0.120622 -> 0.119943
autoencoder: ok
```

`dataset size = 1` counts minibatches, not images: the dataset is a single batch, drawn from the
rows that `--n-total` loads. The printed loss is the mean reconstruction error for this data and
initialization. With targets in $`[0,1]` and outputs constrained to $`[0,1]`, each squared pixel
error is at most one, which bounds the initial mean error but doesn't determine it. A comparison
with another implementation must match the selected pixels, the initialization and the loss
reduction.

The run checks data loading, flattening, reconstruction and optimization. No probability law is
attached to the latent vector. With sixteen observed coordinates and four latent ones,
reconstruction rewards whatever information survives the compression. The decoder can be evaluated
on any four-vector, but the objective doesn't say which latent vectors to sample. A VAE answers
that with a prior and a posterior, and a VQ-VAE restricts the decoder's inputs to a codebook.

# VAE Objective

A VAE adds an approximate posterior $`q_\phi(z\mid x)` and a prior $`p(z)`. When $`\beta=1`, the
objective below is the negative evidence lower bound, and varying $`\beta` reweights the KL penalty
relative to reconstruction {Informal.citep vae2014}[]:

$$`\mathcal L_{\mathrm{VAE}}
=
\mathbb E_{q_\phi(z\mid x)}
  [-\log p_\theta(x\mid z)]
+\beta\,D_{\mathrm{KL}}
  \left(q_\phi(z\mid x)\,\|\,p(z)\right).`

For diagonal Gaussian posterior parameters $`\mu_i` and $`\sigma_i^2`, the KL against a standard
normal has a closed form:

$$`D_{\mathrm{KL}}
=\frac12\sum_i
\left(\mu_i^2+\sigma_i^2-\log\sigma_i^2-1\right)\ge0.`

TorchLean has no runnable VAE command. The executable spec pairs an encoder returning
$`(\mu,\log\sigma^2)` with a decoder, and the reparameterization noise is an argument, as in the
diffusion functions:

```lean (name := genVaeRun)
-- The decoder inverts the encoder mean, so zero noise gives
-- an exact reconstruction.
def genVae : VAE Float [2] [2] :=
  { encoder :=
      { mean := fun x => Tensor.scale x 0.5
        logvar := fun _ => [0.0, 0.0] }
    decoder := fun z => Tensor.scale z 2.0 }

def genObs : Tensor Float [2] := [1.0, -0.5]

#eval show IO Unit from do
  let quiet : Tensor Float [2] := [0.0, 0.0]
  let z := VAE.sampleLatent genVae genObs quiet
  let out := VAE.forward genVae genObs quiet
  let jittered :=
    VAE.forward genVae genObs [0.5, 0.5]
  IO.println s!"latent      = {z}"
  IO.println s!"decoded     = {out}"
  IO.println s!"with noise  = {jittered}"
```
```leanOutput genVaeRun
latent      = [0.500000, -0.250000]
decoded     = [1.000000, -0.500000]
with noise  = [2.000000, 0.500000]
```

With zero noise the model reconstructs its input exactly, because the decoder inverts the encoder
mean. With noise the reconstruction moves by an amount set by $`\log\sigma^2`: the log-variance is
zero here, so $`\sigma=1`, and half a standard deviation of noise moves the output by a full unit.
The KL term separately penalizes the distance of the posterior from the standard normal prior.
With zero noise the loss splits as follows:

```lean (name := genVaeLoss)
#eval show IO Unit from do
  let quiet : Tensor Float [2] := [0.0, 0.0]
  let rec' :=
    VAE.reconstructionLoss genVae genObs quiet
  let kl := VAE.klLoss genVae genObs
  let total :=
    VAE.loss genVae 1.0 genObs quiet
  IO.println s!"reconstruction = {rec'}"
  IO.println s!"kl             = {kl}"
  IO.println s!"total          = {total}"
```
```leanOutput genVaeLoss
reconstruction = 0.000000
kl             = 0.078125
total          = 0.078125
```

The reconstruction is exact and the total is still positive, because the encoder puts the
posterior mean away from zero, so the posterior differs from the standard normal prior. Zero noise
selects one point of the reparameterized expression; it doesn't remove the posterior's variance or
its KL cost. In the other direction, the noisy forward pass above changes the sampled latent and
the decoded value with the same posterior parameters.

## KL Loss Reduction

PyTorch gives the per-coordinate KL values for the same posterior, with their sum and mean:

```
# TorchLean's default reduction averages these two
# coordinate contributions.
mu = torch.tensor([0.5, -0.25])
q = torch.distributions.Normal(mu, torch.ones(2))
p = torch.distributions.Normal(torch.zeros(2), torch.ones(2))
per = torch.distributions.kl_divergence(q, p)
print(per.tolist(), per.sum().item(), per.mean().item())
```

```
[0.125, 0.03125] 0.15625 0.078125
```

Per coordinate the values are $`\mu^2/2`, namely $`0.125` and $`0.03125`. Their sum, $`0.15625`, is
the KL divergence of the joint diagonal Gaussian, the quantity in the formula above. TorchLean's
executable `klLoss` returns their mean, $`0.078125`, at its default reduction `.mean`, and their
sum at `.sum`. Other objectives can use weighted reductions, so their definitions have to be
checked before scales are compared.

For a fixed positive latent width, rescaling the KL term alone doesn't change its minimizers. In a
reconstruction-plus-KL objective, however, replacing the sum by a mean changes its weight relative
to reconstruction unless $`\beta` is adjusted, and comparing the executable mean with a PyTorch
implementation that sums coordinates requires multiplying by the latent width.

Reparameterization is also the reason the noise is passed as a value. For fixed noise,
$`z_i=\mu_i+\exp(\mathrm{logvar}_i/2)\epsilon_i` is a deterministic function of the encoder
outputs, with derivatives one and $`\tfrac12\exp(\mathrm{logvar}_i/2)\epsilon_i` with respect to
them over the reals. The same supplied noise can therefore be used to compare two evaluations or to
trace a derivative, whereas fresh noise would change the function's input as well as the posterior
parameters. This pathwise calculation is separate from the distribution of whatever generator
supplies the noise.

The nonnegativity theorem is about the KL term `VAE.klToStandard`, the program that `klLoss` and
the training objective run, in the pure interpreter over $`\mathbb R`, for all posterior parameters
and either reduction:

```lean (name := genVaeKlType)
#check @VAE.klToStandard_nonneg
```
```leanOutput genVaeKlType (whitespace := lax)
@VAE.klToStandard_nonneg :
  ∀ {latent : Shape} (mu logvar : Tensor ℝ latent) (reduction : Loss.Reduction),
    0 ≤ Tensor.item (VAE.klToStandard mu logvar reduction)
```

The program evaluates a hyperbolic form at the log-variance clamped to $`[-1,1]` and adds
correction terms for the part outside that interval. Over $`\mathbb R` these terms add up to the
closed form (`VAE.klToStandard_eq_sum`), so the theorem covers the program that `klLoss`
evaluates. Applying it to a `Float` evaluation needs a separate argument about rounding.

The equality case identifies the posterior at which the regularizer vanishes:

```lean (name := genVaeKlZero)
#check @VAE.klToStandard_eq_zero_iff
```
```leanOutput genVaeKlZero (whitespace := lax)
@VAE.klToStandard_eq_zero_iff :
  ∀ {latent : Shape} {mu logvar : Tensor ℝ latent} {reduction : Loss.Reduction},
    Tensor.item (VAE.klToStandard mu logvar reduction) = 0 ↔ mu = 0 ∧ logvar = 0
```

The KL term vanishes exactly when every coordinate is already standard normal. The proof is the
elementary inequality $`e^x\ge 1+x` applied coordinatewise, with equality only at zero.

# Discrete Codes

A VQ-VAE replaces the continuous latent with a lookup into a finite codebook
{Informal.citep vqvae2017}[]. The encoder produces $`z_e(x)`, the nearest code $`e_k` replaces it,
and the decoder sees only the code. The objective has three terms:

$$`\mathcal L_{\mathrm{VQ}}
=\underbrace{\|x-\mathrm{dec}(e_k)\|^2}_{\text{reconstruction}}
+\underbrace{\|e_k-z_e(x)\|^2}_{\text{codebook}}
+\beta\underbrace{\|z_e(x)-e_k\|^2}_{\text{commitment}}.`

The second and third terms have the same value but train different parameters: the codebook term
moves the selected embedding toward a fixed encoder output, and the commitment term moves the
encoder output toward a fixed embedding. TorchLean keeps the scalar objectives in `VQVAE` and
implements the two gradient paths in
{src "TorchLean/NN/Models/VQVAE/Autograd.lean"}[`VQVAE.Autograd`], where `codebookLoss` detaches
the encoder output and `commitmentLoss` detaches the selected code.

Reconstruction needs a third rule. The decoder receives `Op.straightThrough` of the encoder output
and the selected code, whose value is the selected code itself, bit for bit. The incoming decoder
cotangent passes to the encoder, and the codebook receives no reconstruction gradient through this
operator. This is the straight-through estimator, a derivative rule specified separately from the
hard nearest-code selection; there is no claim that a hard argmin has this derivative in the
classical sense.

For a latent with $`n` coordinates and an incoming reconstruction cotangent $`g`, the encoder
receives $`g + (2\beta/n)(z_e-e_k)` and the selected code receives $`(2/n)(e_k-z_e)`, while the
unselected code rows receive zero. `straightThroughGradients` in the spec states these roles. The
evaluations below look at forward loss values only, which can't distinguish a correctly detached
implementation from one that sends both auxiliary gradients through both arguments.

The example has a three-entry codebook over a two-dimensional latent, with an identity encoder and
decoder:

```lean (name := genVqDist)
def genBook : Codebook Float 3 [2] :=
  { embedding := fun i =>
      match i with
      | 0 => [0.0, 0.0]
      | 1 => [1.0, 1.0]
      | 2 => [-1.0, 0.5] }

def genVq : VQVAE Float [2] [] [2] 3 :=
  { encoder := fun x => x
    codebook := genBook
    decoder := fun z => z }

/-- Nearest code by mean squared distance, with the first
index winning ties. -/
def genNearest {n : Nat} [NeZero n] {latent : Shape}
    (book : Codebook Float n latent)
    (z : Tensor Float latent) : Fin n :=
  let dist (i : Fin n) : Float :=
    Tensor.mseLoss (book.embedding i) z
  (List.finRange n).foldl
    (fun best i => if dist i < dist best then i else best)
    ⟨0, Nat.pos_of_neZero n⟩

#eval show IO Unit from do
  let dists := (List.finRange 3).map (fun i =>
    Tensor.mseLoss (genBook.embedding i) genObs)
  IO.println s!"distances = {dists}"
  IO.println s!"nearest   = {genNearest genBook genObs}"
```
```leanOutput genVqDist
distances = [0.625000, 1.125000, 2.500000]
nearest   = 0
```

The argmin is written here because the spec deliberately has none. `VQVAE.quantized` takes the
codes as an argument, one at each position of a batch (a single one here, at the empty batch), so
the model says nothing about how they were chosen. Code selection is separated from decoding in
the same way that the diffusion functions separate noise generation from noising.

PyTorch computes the same three distances:

```
book = torch.tensor([[0., 0.], [1., 1.], [-1., 0.5]])
z = torch.tensor([1.0, -0.5])
d = ((book - z) ** 2).mean(dim=1)
print(d.tolist(), int(d.argmin()))
```

```
[0.625, 1.125, 2.5] 0
```

With the selected index, the three loss terms are:

```lean (name := genVqLoss)
#eval show IO Unit from do
  let codes := Tensor.scalar (genNearest genBook genObs)
  let vq := VQVAE.quantized genVq codes
  let recon :=
    VQVAE.reconstructionLoss genVq genObs codes
  let cb := VQVAE.codebookLoss genVq genObs codes
  let total := VQVAE.loss genVq 0.25 genObs codes
  IO.println s!"z_q    = {vq}"
  IO.println s!"recon  = {recon}"
  IO.println s!"book   = {cb}"
  IO.println s!"total  = {total}"
```
```leanOutput genVqLoss
z_q    = [0.000000, 0.000000]
recon  = 0.625000
book   = 0.625000
total  = 1.406250
```

All three terms equal $`0.625` because the encoder and decoder are identities, so the total is
$`(1+1+\beta)\cdot0.625` with $`\beta=0.25`. Forcing code one instead gives a larger loss,
$`2.25\cdot1.125`:

```lean (name := genVqWrong)
#eval show IO Unit from do
  let one : Tensor (Fin 3) [] := Tensor.scalar 1
  let vq := VQVAE.quantized genVq one
  let total := VQVAE.loss genVq 0.25 genObs one
  IO.println s!"z_q   = {vq}"
  IO.println s!"total = {total}"
```
```leanOutput genVqWrong
z_q   = [1.000000, 1.000000]
total = 2.531250
```

With a learned nonlinear decoder, the nearest code in latent distance need not give the smallest
reconstruction error.

The latent width affects the training scale even when the nearest-code ordering doesn't change. A
mean squared distance divides each coordinate's contribution by the number of latent coordinates,
and the gradient formulas above have the same divisor, so switching from a sum to a mean with a
fixed commitment weight changes the update relative to reconstruction. That the codebook and
commitment losses share a value changes neither this scaling nor their different stop-gradient
roles.

## Nearest-Code Hypothesis

The theory layer doesn't prove any particular argmin correct. It defines the nearest-code predicate
with the Euclidean distance and proves that a nonempty codebook always has a nearest code:

```lean (name := genVqThm)
#check @VQVAE.exists_isNearestCode
```
```leanOutput genVqThm (whitespace := lax)
@VQVAE.exists_isNearestCode :
  ∀ {numCodes d : ℕ} [NeZero numCodes] (embedding : Fin numCodes → Fin d → ℝ)
    (z : Fin d → ℝ), ∃ idx, VQVAE.IsNearestCode embedding z idx
```

`IsNearestCode embedding z idx` says that no code is closer to `z` than code `idx`. A CUDA argmin
kernel, a NumPy `argmin` or the Lean fold above each needs a separate argument that its result
satisfies `IsNearestCode`. Tied nearest codes have the same quantization distance, but their
embeddings can differ, so the decoder can produce different reconstructions and reconstruction
losses from them.

`IsNearestCode` compares Euclidean distances, whereas the executable `codebookLoss` uses
`Tensor.mseLoss`, the squared distance divided by the latent size. Over the reals and for a
nonempty latent shape both give the same nearest codes, since the mean squared error is the squared
distance divided by a positive constant. Using `IsNearestCode` for the executable mean requires
stating that relationship and accounting for the change of scalar arithmetic.

# Adversarial Training

A GAN replaces the explicit likelihood with a second network, the discriminator. TorchLean's spec
uses the least-squares form {Informal.citep lsgan2017}[], which regresses the discriminator's
scores onto targets instead of using a log-loss:

$$`\mathcal L_D=(D(x)-1)^2+D(G(z))^2,
\qquad
\mathcal L_G=(D(G(z))-1)^2.`

Both networks are built from the same shape configuration as the autoencoder, since a generator is
a decoder from the latent space and a discriminator is an encoder onto a single score:

```lean (name := genGanRun)
-- The generator and the discriminator are initialized with
-- different seeds.
def genGanConf : nn.Generative.Config :=
  { dataWidth := 4, hiddenWidth := 4, latentWidth := 2 }

abbrev genLat : Shape := genGanConf.latentShape [1]
abbrev genData : Shape := genGanConf.dataShape [1]
abbrev genScore : Shape := genGanConf.scoreShape [1]

def genG : nn.Builder (nn.Sequential genLat genData) :=
  nn.Generative.generator genGanConf [1]

def genD : nn.Builder (nn.Sequential genData genScore) :=
  nn.Generative.discriminator genGanConf [1]

#eval do
  let g ← nn.Module.instantiate (nn.build 1 genG)
    { backend := .maintained cpu }
  let d ← nn.Module.instantiate (nn.build 2 genD)
    { backend := .maintained cpu }
  g.eval
  d.eval
  let z : Tensor Float32 [1, 2] := [[0.5, -0.5]]
  let real : Tensor Float32 [1, 4] := [[1.0, 0.0, 1.0, 0.0]]
  let fake ← g.forward z
  let scoreFake ← d.forward fake
  let scoreReal ← d.forward real
  let sf := scoreFake (0, (0, ()))
  let sr := scoreReal (0, (0, ()))
  IO.println s!"G z     = {fake}"
  IO.println s!"D (G z) = {scoreFake}"
  IO.println s!"D x     = {scoreReal}"
  let lossG := (sf - 1.0) * (sf - 1.0)
  let lossD := (sr - 1.0) * (sr - 1.0) + sf * sf
  IO.println s!"L_G     = {lossG}"
  IO.println s!"L_D     = {lossD}"
```
```leanOutput genGanRun
G z     = [[0.469412, 0.508243, 0.458092, 0.125636]]
D (G z) = [[-0.199216]]
D x     = [[-0.042200]]
L_G     = 1.438119
L_D     = 1.125867
```

On this pair of inputs the discriminator's scores are about $`-0.0422` for the real input and
$`-0.1992` for the generated one. The generator loss is $`(-0.1992-1)^2\approx1.4381`, and the
discriminator loss adds $`(-0.0422-1)^2` and $`(-0.1992)^2`, about 1.1259. These are evaluations
at single points, not expectations over either distribution. Scores 1 on the real input and 0 on
the generated input give instead:

```
# Perfect discriminator scores leave the generator loss at 1.
d_real, d_fake = torch.tensor(1.0), torch.tensor(0.0)
print(((d_real - 1) ** 2 + d_fake ** 2).item(), ((d_fake - 1) ** 2).item())
```

```
0.0 1.0
```

On this fixed pair these scores minimize $`\mathcal L_D` at zero and leave $`\mathcal L_G=1`. The
generator tries to move the score of its output toward 1, while the discriminator tries to keep it
near 0, so a change to either network changes the other's objective, and a single loss value says
nothing about sample quality.

The following theorem from
{src "TorchLean/NN/Models/GAN/Loss.lean"}[`TorchLean/NN/Models/GAN/Loss.lean`] states that the
discriminator loss vanishes at perfect scores, for every model and every pair of inputs:

```lean (name := genGanThm)
#check @GAN.discriminatorLoss_eq_zero
```
```leanOutput genGanThm (whitespace := lax)
@GAN.discriminatorLoss_eq_zero :
  ∀ {latent obs : Shape} (model : GAN ℝ latent obs) (xReal : Tensor ℝ obs)
    (z : Tensor ℝ latent),
  model.discriminator xReal = GAN.realTarget →
    model.fakeScore z = GAN.fakeTarget →
      model.discriminatorLoss xReal z = 0
```

Evaluating `D (G z)` checks the forward composition. Adversarial training also needs the
generator's gradient to flow through the discriminator, alternating parameter updates and control
over which network receives gradients in each update. The spec writes each objective once, as
`GAN.discriminatorObjective` and `GAN.generatorObjective` over any interpreter, and
`GAN.discriminatorLoss` and `GAN.generatorLoss` run them in the pure interpreter.
`GAN.discriminatorProgram` and `GAN.generatorProgram` run the same objectives on the tape over the
states of two sequential models. The first takes the generated observation as an input, so its
gradient reaches only the discriminator. The second takes the discriminator's state as an input, so
a trainer that holds the generator's state updates only the generator, while the gradient still
flows through the discriminator. `GAN.discriminatorProgram_eq` and `GAN.generatorProgram_eq` prove
that both programs evaluate to the losses of `GAN.ofSequential`, the GAN record of the two models
at their states. That record takes a scalar score, so `D` above would first reshape its one-entry
score. There's no runnable GAN training command.

Neither objective is a probability, and a negative initial score is valid for this unconstrained
scalar output. A comparison of GAN runs has to say which network's update produced each loss
value.

# Masked Autoencoding

Masked autoencoding trains a reconstruction model on partially hidden inputs
{Informal.citep mae2022}[]: part of the image is hidden, the model reconstructs it, and only the
hidden coordinates are scored:

$$`L_{\mathrm{MAE}}
=\frac1{|M|}\sum_{i\in M}
\left(\widehat x_i-x_i\right)^2,`

where $`M` is the set of hidden coordinates. The mask and the loss must use the same set $`M`; a
loss averaged over all pixels can be made small by copying the visible ones.

In TorchLean the mask is an ordinary value. `SelfSupervised.BlockMask.apply` zeros whole blocks of
a tensor according to a per-axis block policy, a period and a phase. On a $`4\times4`
single-channel image with $`2\times2` blocks and period four, exactly one block is hidden:

```lean (name := genMask)
-- Blocks over the two spatial axes; the channel axis is
-- not blocked.
def genMaeBlocks : Tensor (Option Nat) [3] :=
  [none, some 2, some 2]

def genImage : Tensor Float [1, 4, 4] :=
  [[[1.0, 2.0, 3.0, 4.0],
    [5.0, 6.0, 7.0, 8.0],
    [9.0, 10.0, 11.0, 12.0],
    [13.0, 14.0, 15.0, 16.0]]]

#eval show IO Unit from do
  let masked :=
    SelfSupervised.BlockMask.apply genImage genMaeBlocks 4 0
  IO.println s!"{masked}"
```
```leanOutput genMask (whitespace := lax)
[[[0.000000, 0.000000, 3.000000, 4.000000],
  [0.000000, 0.000000, 7.000000, 8.000000],
  [9.000000, 10.000000, 11.000000, 12.000000],
  [13.000000, 14.000000, 15.000000, 16.000000]]]
```

With `none` on the channel axis, that axis takes no part in block indexing, so a hidden spatial
block removes all color channels at those pixels. Hiding a single channel would leave the others
at the same location visible, which is a different reconstruction task.

The same policy gives the support of the loss, as flat indices into a flattened prediction:

```lean (name := genMaskIdx)
-- One channel, then three channel planes.
#eval show IO Unit from do
  let small := SelfSupervised.BlockMAE.hiddenIndices
    (dataShape := [1, 4, 4]) genMaeBlocks 4 0
  let cifar := SelfSupervised.BlockMAE.hiddenIndices
    (dataShape := [3, 4, 4]) genMaeBlocks 4 0
  IO.println s!"one channel  = {small.map (fun i => i.val)}"
  IO.println s!"three chans  = {cifar.map (fun i => i.val)}"
  IO.println s!"count        = {cifar.size} of 48"
```
```leanOutput genMaskIdx (whitespace := lax)
one channel  = #[0, 1, 4, 5]
three chans  = #[0, 1, 4, 5, 16, 17, 20, 21, 32, 33, 36, 37]
count        = 12 of 48
```

That is twelve of forty-eight coordinates, four per channel, offset by sixteen because each channel
is a $`4\times4` plane. The runnable `mae` command builds its loss weights from these indices,
weight $`1/12` on each hidden coordinate and zero on every visible one, so its masking and its
scoring come from one policy.

`SelfSupervised.BlockMAE.sample` pairs the masked input with a target taken from the original
image:

```lean (name := genMaeSample)
-- The target comes from the unmasked image.
#eval show IO Unit from do
  let pair ← IO.ofExcept
    (SelfSupervised.BlockMAE.sample []
      (dataShape := [1, 4, 4]) 8
      genMaeBlocks 4 0 genImage)
  IO.println s!"target = {pair.target}"
```
```leanOutput genMaeSample (whitespace := lax)
target = [1.000000, 2.000000, 3.000000, 4.000000, 5.000000,
  6.000000, 7.000000, 8.000000]
```

Coordinates 0, 1, 4 and 5 appear in the target with their true values 1, 2, 5 and 6, while the
model's input has zeros there. The width argument truncates the target to a flat prefix and is
validated: asking for more coordinates than the data holds returns an error instead of a padded
tensor.

The runnable command builds a compact ViT around this, with $`2\times2` patches of stride two, a
token width of four, two attention heads, one encoder block and a linear pixel decoder. The
published MAE is asymmetric: its encoder processes only the visible patches, and a lightweight
decoder reconstructs the image from the encoded patches and mask tokens {Informal.citep mae2022}[].
The compact command instead passes the zero-masked image through its ViT, which exercises patch
extraction, token attention and masked-only scoring but not the encoder's omission of masked
patches.

```terminal
# One reconstruction update with the default masking
# configuration.
scripts/lake.sh exe torchlean mae --device cpu --steps 1 --n-total 1 --log false
```

```terminal +output
[TorchLean] arithmetic: native binary32
[TorchLean] device: cpu
mae: CIFAR masked reconstruction (device=cpu)
dataset size = 1
mean_loss(before training) = 0.473153
mean_loss(after training) = 0.497867
steps=1 arithmetic=native scalar=Float32 loss=0.473153 -> 0.497867
mae: ok
```

A single optimizer update need not lower the loss, and this one raises the masked reconstruction
error from `0.473153` to `0.497867`.

The MAE and autoencoder losses differ in architecture, normalization and scoring support, so their
magnitudes say nothing about whether the masking is implemented correctly. The hidden-index
calculation above is the check that the mask and the scoring support agree.

# What the Results Cover

Each result covers what its source can establish:

:::table +header
*
  * Claim
  * What produced it
  * What it covers
*
  * `alphaBars` values, DDIM roundtrip, VAE and VQ-VAE losses
  * evaluation during the guide build
  * these inputs, at `Float`, in the build's runtime
*
  * `stateShapes`, input and output shapes
  * type-level computation
  * every model built from that config
*
  * losses before and after training, PPM or JSON written
  * one CLI run
  * one optimization trajectory, one artifact
*
  * sampler Lipschitz bounds
  * a proof over $`\mathbb R`
  * every step satisfying the stated hypotheses
*
  * KL nonnegativity and its equality case
  * a proof over $`\mathbb R`
  * the KL term `VAE.klToStandard`, which `klLoss` evaluates
*
  * existence of a nearest code
  * a proof over $`\mathbb R`
  * every nonempty codebook and encoder output
*
  * backend capsule
  * runtime provenance record
  * how one accelerated operation was provided
:::

# Limitations

Three connections are still missing:

- The image-DDIM bridge relates the cyclic API index, the clean-state coefficient and the time
  channel, and the runnable reverse step is `ImageDDIM.stepFromEps` itself. A loaded schedule is
  related to the spec only through its coefficient table, and the sampler stability results take
  the step's Lipschitz or contraction bound as a hypothesis.
- Over $`\mathbb R`, the KL theorems are about `VAE.klToStandard`, the program that `klLoss`
  evaluates. The evaluations above run at `Float`, and no theorem bounds the rounding between
  those values and the real-valued ones.
- `GAN.ofSequential` reads the API's generator and a discriminator with a scalar score as a GAN
  record, and the two GAN programs over their states evaluate to its losses. An adversarial
  trainer still requires implementing and testing the alternating updates.

# Further Reading

- {Informal.citet ddpm2020}[] is the source of the forward process and the training objective,
  including the closed form of $`q(x_t\mid x_0)` used above (Section 2).
- {Informal.citet ddim2021}[] introduces the deterministic sampler that `ImageDDIM.stepFromEps`
  implements.
- {Informal.citet vae2014}[] is the source of the reparameterization trick, which is why the noise
  is an argument in every function on this page.
- {Informal.citet vqvae2017}[] introduces the codebook and the three-term objective.
- {Informal.citet lsgan2017}[] is the least-squares adversarial objective the spec uses instead of
  the original log-loss.
- {Informal.citet mae2022}[] is the masked-image objective the `mae` command is modeled on.
- {Informal.citet pytorch2019}[] documents the framework every comparison here was run against.
