---
title: Diffusion Walkthrough
---

This example implements a denoising diffusion probabilistic model (DDPM) in Lean: a forward process
that adds Gaussian noise to images, a network trained to predict that noise, and a deterministic
DDIM sampler that uses the predictions to reconstruct or generate an image. The model, training
code, sampler and mathematical definitions are all TorchLean code.

<figure class="media-slab">
  <img src="{{ '/assets/media/examples/diffusion_imagenette64_real_vs_generated_plot.png' | relative_url }}" alt="Real Imagenette image, diffusion-generated sample, and diffusion reconstruction"/>
  <figcaption>Figure 1. Left to right: a real Imagenette image, a generated sample, and a
  reconstruction of the real image.</figcaption>
</figure>

The saved comparison in Figure 1 uses Imagenette-derived 64×64 images, enlarged for display. Its
generated sample is still noisy, and it isn't the output of the one-step CIFAR-10 run below.

## The Model

Let $\beta_0, \ldots, \beta_{T-1}$ be a variance schedule, $\alpha_t = 1 - \beta_t$, and
$\bar\alpha$ the cumulative products, with $\bar\alpha_0 = 1$ for the clean image and
$\bar\alpha_{t+1} = \bar\alpha_t \alpha_t$. The forward process takes a clean image $x_0$ to the
noisy state

$$
  x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon,
  \qquad \varepsilon \sim \mathcal{N}(0, I).
$$

A denoiser $\varepsilon_\theta(x_t, t)$ is trained to predict the noise, by minimizing the mean
squared error between $\varepsilon_\theta(x_t, t)$ and $\varepsilon$ over images, timesteps and
noise draws. A sampler then runs the process backward from noise, using the predicted noise at
each step.

The deterministic DDIM sampler ($\eta = 0$) first estimates the clean image and then remixes it at
the previous noise level:

$$
  \hat x_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\, \hat\varepsilon}{\sqrt{\bar\alpha_t}},
  \qquad
  x_{t-1} = \sqrt{\bar\alpha_{t-1}}\, \operatorname{clamp}_{[-1,1]}(\hat x_0)
    + \sqrt{1 - \bar\alpha_{t-1}}\, \hat\varepsilon,
$$

with $\hat\varepsilon = \varepsilon_\theta(x_t, t)$. It calls the denoiser once per step and adds no
noise, so the starting noise and the denoiser determine the whole reverse path.

## Run It First

A small version prepares the CIFAR-10 arrays and trains a tiny model for one step.
The CUDA commands need a compatible LibTorch SDK and GPU (see the
[installation guide]({{ '/installation/' | relative_url }})). On an AMD GPU, swap `-Kcuda=true` for
`-Krocm=true` and use a ROCm build of torch
([AMD ROCm]({{ '/installation/#amd-rocm' | relative_url }})). The commands keep `--device cuda`
there too, since ROCm's torch shows the GPU as a `cuda` device:

```bash
python3 scripts/datasets/download_example_data.py --cifar10
scripts/lake.sh -Kcuda=true exe torchlean diffusion --device cuda \
  --dataset cifar10 --n-total 1 --steps 1 --hidden-c 1 --T 2
```

A longer CUDA run uses 800 images and 50 training steps, and saves the loss history as JSON and a
generated image as a PPM file:

```bash
python3 scripts/datasets/download_example_data.py --cifar10 --cifar10-limit-train 800

scripts/lake.sh -Kcuda=true exe torchlean diffusion --device cuda \
  --dataset cifar10 --n-total 800 --steps 50 --hidden-c 8 \
  --log data/examples/diffusion_trainlog.json \
  --sample-ppm data/examples/diffusion_sample.ppm
```

## Data

TorchLean doesn't decode JPEG or PNG inside Lean. Image decoding and resizing happen before Lean,
and the Lean side receives fixed-layout `.npy` tensors and checks their shapes.

Lean loads the arrays as tensors with axes ordered as `[batch, channel, height, width]`, checks
their shapes and class range, and batches them. This is a layout convention for the dataset, not a
separate image tensor type.

`TorchLeanExamples.Models.Generative.Diffusion` has two dataset modes:

- CIFAR-10 as $(N,3,32,32)$ arrays, cropped to $4\times4$ patches by this compact example.
- ImageNet-style folders converted to $(N,3,64,64)$ arrays (Imagenette, Tiny-ImageNet, or any
  folder with class subdirectories).

A training batch is prepared in four steps:

1. Build a labeled source over `.npy` files.
2. Load it into a dataset.
3. Create a shuffled batch loader.
4. Map pixel values from $[0,1]$ into the diffusion range $[-1,1]$.

The last step rescales the cropped minibatch with one call:

```lean
pure (Diffusion.unitToSignedUnit unitImage)
```

`Diffusion.unitToSignedUnit` keeps the tensor shape and only rescales values from $[0,1]$ to
$[-1,1]$.

## The Specification

The definitions in `TorchLean.NN.Models.Diffusion` and its submodules state the model above. In the
excerpts that follow, we work in the `TorchLean.Diffusion` namespace with
`open TorchLean.Tensor`, and the arithmetic definitions assume `[Storage α] [Context α]` and take
`T` and `s` as implicit parameters. `EpsModel` describes a denoiser that takes a noisy tensor and a
timestep and predicts the noise:

```lean
structure EpsModel (α : Type) (s : Shape) [TorchLean.Storage α] where
  eps : Tensor α s → α → Tensor α s
```

The forward process is a total tensor definition, first at one cumulative coefficient and then at a
schedule timestep:

```lean
def qSampleAt (alphaBar : α) (x0 eps : Tensor α s) : Tensor α s :=
  Tensor.scale x0 (sqrtNonneg alphaBar) + Tensor.scale eps (sqrtNonneg (1 - alphaBar))

def qSample (sched : VPSchedule α T) (x0 : Tensor α s) (t : Fin (T + 1)) (eps : Tensor α s) :
    Tensor α s :=
  qSampleAt (sched.alphaBar t) x0 eps
```

The training objective is the mean squared error of the predicted noise:

```lean
def epsPredLoss (sched : VPSchedule α T) (model : EpsModel α s)
    (x0 : Tensor α s) (t : Fin (T + 1)) (eps : Tensor α s) : α :=
  let x_t := qSample (α := α) (T := T) (s := s) sched x0 t eps
  let tScalar : α := VPSchedule.timeOfIndex (α := α) (T := T) t
  let epsHat := model.eps x_t tScalar
  Tensor.mseLoss (α := α) (shape := s) epsHat eps
```

The surrounding modules define:

- the discrete VP schedule `VPSchedule` with $\beta_t$, $\alpha_t=1-\beta_t$ and the cumulative
  products $\bar{\alpha}\_t$, where `alphaBar_succ` proves $\bar\alpha_{t+1}=\bar\alpha_t\alpha_t$
  in every scalar type, each product rounded as the scan rounds it,
- two reverse samplers:

  - DDPM: a stochastic reverse step with per-step noise inputs,
  - DDIM ($\eta=0$): `ImageDDIM.sample`, a deterministic reverse loop that calls the noise
    predictor once per step and adds no noise.

The sampler theorems cover mechanics rather than measure-level claims. `ImageDDIM.stepSystem`
packages one DDIM step, with a pure predictor, as a real-valued dynamical system, so the
dynamical-system definitions and theorems apply to it: a Lipschitz or contraction bound for the
step carries over to the system (`ImageDDIM.stepSystem_lipschitz_of_step_lipschitz`,
`ImageDDIM.stepSystem_contracts_of_step_contracts`). `eulerStep_l2_lipschitz` proves that one
explicit Euler step of the probability-flow ODE is $(1 + |\Delta t| L)$-Lipschitz in L2 when the
vector field is $L$-Lipschitz, and both samplers return their initial state after zero steps. These
theorems don't cover measure-level claims such as ELBO optimality or the equivalence of the reverse
SDE and the probability-flow ODE.

## The Network

The runnable command instantiates a concrete neural network as the denoiser and then uses the
public data API to build training samples. The model makes two choices:

1. The noise predictor is a residual CNN that preserves resolution
   (`nn.NoisePredictor.residual`).
2. Time enters as an extra channel: when the data has $c$ channels, the input has $c+1$ channels,
   and the last one is the normalized timestep broadcast across spatial positions.

To append the time channel, the helper takes the leading dimensions and spatial extents and returns
a tensor with one additional channel:

```lean
def modelInput {batchSize c h w : Nat}
    (x_t : Tensor Float (Diffusion.sampleShape [batchSize] c ([h, w] : Tensor Nat [2])))
    (tNorm : Float) :=
  Diffusion.appendTimeChannel [batchSize] ([h, w] : Tensor Nat [2]) x_t tNorm
```

The configuration sets the image size and hidden channel count, and the constructor builds the
convolutions and residual blocks and initializes their parameters from a seed:

```lean
def config (c h w hiddenChannels : Nat) :
    nn.NoisePredictor.Config 2 :=
  { dataChannels := c
    spatial := [h, w]
    hiddenChannels := hiddenChannels
    kernelRadius := ![1, 1] }

def model (c h w hiddenChannels : Nat) :
    nn.Builder (nn.Sequential (input c h w) (output c h w)) :=
  by
    let built :=
      nn.NoisePredictor.residual
        (config c h w hiddenChannels) (batchShape := [batchSize])
    rw [nn.NoisePredictor.Config.inputShape,
      nn.NoisePredictor.Config.outputShape] at built
    simpa [input, output, config] using built
```

Here `2` is the spatial rank, and a kernel radius of one means every convolution is a `3 x 3`
same-padding kernel. The contract is dimension-general: the input has arbitrary leading axes, one
channel axis and any number of spatial axes. The runnable image example instantiates it with
batch, channel, height and width axes, and its output predicts noise with the original data shape.
The `rw`/`simpa` step makes the constructor's computed shapes line up with the example's `input`
and `output` abbreviations.

## Training

The model is trained to predict $\varepsilon$, the noise added to the image. Each step:

1. picks a real image batch $x_0$,
2. picks a timestep $t$,
3. samples noise $\varepsilon$,
4. pairs `appendTimeChannel x_t tNorm` with the target noise $\varepsilon$,
5. takes an optimizer step on MSE.

TorchLean represents the supervised pair as a `Sample.Supervised` value.
`TorchLean.Diffusion.trainingSample` constructs $x_t$ from $x_0$ and $\varepsilon$ by applying the
specification's `qSampleAt` to the stored coefficient of the selected timestep.

That helper performs the schedule lookup, the noising formula, the time-channel append and the
supervised-pair construction. The noise comes from a seed or from a supplied tensor:

```lean
def samples {batchSize c h w T : Nat} (schedule : Diffusion.Schedule T)
    (x0 eps : Tensor Float (Diffusion.sampleShape [batchSize] c ([h, w] : Tensor Nat [2])))
    (seed step : Nat) :=
  let sample :=
    Diffusion.trainingSample [batchSize] ([h, w] : Tensor Nat [2]) schedule x0
      (seed := seed) (step := step)
  let sampleFromNoise :=
    Diffusion.trainingSample [batchSize] ([h, w] : Tensor Nat [2]) schedule x0 step (noise := eps)
  (sample, sampleFromNoise)
```

Schedule length is part of the type, so a `Schedule T` for `T` diffusion steps can't be used with a
different timestep count. Before constructing its first sample, the runnable command rejects
`T = 0`. Each `(seed, step)` pair determines the sampled noise, and `step` also selects the
schedule coefficient.

## Sampling with DDIM

For the reverse update, the runnable example uses `TorchLean.Diffusion.ImageDDIM.stepFromEps`, the
DDIM step above. By default it:

- estimates $\hat{x}_0$ from $x_t$ and $\hat{\varepsilon}$,
- clamps it to $[-1,1]$,
- recombines it using the previous schedule coefficients.

The step takes the denominator floor, the adjacent schedule coefficients, the current sample and
the predicted noise:

```lean
def previous {s : Shape} (abPrev ab : Float) (x_t epsHat : Tensor Float s) : Tensor Float s :=
  Diffusion.ImageDDIM.stepFromEps 1e-12 abPrev ab x_t epsHat
```

The optional `postprocess` argument replaces the clamp applied to the estimated clean image before
remixing (it must preserve the tensor shape). For an unclipped reconstruction:

```lean
def previousUnclipped {s : Shape} (abPrev ab : Float) (x_t epsHat : Tensor Float s) :
    Tensor Float s :=
  Diffusion.ImageDDIM.stepFromEps 1e-12 abPrev ab x_t epsHat
    (postprocess := fun reconstructed => reconstructed)
```

The denominator uses $\sqrt{\bar\alpha_t}$ when that value is strictly greater than
`denominatorFloor`, and the floor otherwise. The runnable example passes `1e-12`.
`ImageDDIM.sample` passes both choices through each step. A different postprocessor or floor
changes the sampler's function, even when the model and schedule are unchanged.

The runnable sampler is the image-DDIM specification itself, run in `IO` with the trained network
as its predictor. Sharing the specification says nothing about denoiser accuracy or sample quality.

The sampler also produces three views of one image:

- a reference image (the real $x_0$),
- a noisy image at a chosen timestep,
- a reconstruction from DDIM reverse steps starting at that timestep.

## Evaluating a Run

A finished run leaves both the saved images and the loss log. A lower noise-prediction loss does
not by itself mean the generated images look better, so both outputs matter when comparing
sampling settings, noise schedules or model widths.

Opening `TorchLeanExamples.Models.Generative.Diffusion` in VS Code with the Lean Infoview enabled
gives interactive views: its widgets display tensor summaries, graph and shape views, and saved
JSON logs next to the source.

Source entry points:

- [`TorchLeanExamples.Models.Generative.Diffusion`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Models/Generative/Diffusion.lean)
- [`TorchLeanExamples/Models/Generative`](https://github.com/lean-dojo/TorchLean/tree/main/TorchLeanExamples/Models/Generative)
- [Generative Models]({{ '/blueprint/Modern-Architectures-and-Applications/Generative-Models/' | relative_url }})
