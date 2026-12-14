---
title: Scientific ML
---

This page covers two standard ways of training a neural network for a differential equation, both
run in TorchLean. A Fourier neural operator (FNO) learns the solution operator of Burgers' equation
from simulated solutions. A physics-informed neural network (PINN) learns a solution of a Poisson
problem from the equation and its boundary conditions alone. A third part describes separate Lean
checkers for exported PDE residuals and datasets, and what their results establish.

## Burgers' Equation

Burgers' equation is a standard nonlinear PDE benchmark. In viscous form,

$$
  u_t + u\,u_x = \nu u_{xx},
$$

where the solution is a scalar field $u(x,t)$. The nonlinear term $u\,u_x$ transports features
through the domain, while the viscosity term $\nu u_{xx}$ smooths them. A model of this equation
has to learn a time evolution, not a static regression label, which makes Burgers a compact
benchmark for scientific ML.

There are two common neural approaches.

An operator-learning model sees examples of whole functions: given an initial condition $u_0(x)$,
it learns to predict a later field $u(x,T)$. The FNO below follows that setup.

A physics-informed model represents a candidate solution $u_\theta(x,t)$ and measures how well it
satisfies the PDE residual at sampled points. The PINN-style checking path applies when the object
to check is a residual, a bound or a certificate attached to the PDE, in addition to the predicted
field.

For the FNO, each initial condition is paired with the solution at a later time:

$$
  \text{input } a = u_0(x),
  \qquad
  \text{target } u = u(x,T),
$$

so the learned object is a map between functions,

$$
  \mathcal{G}_\theta : u_0(x) \mapsto u(x,T).
$$

In the public `burgers_data_R10.mat` file used by many FNO tutorials, the field `a` stores the
initial conditions and the field `u` stores the final solutions. The data script downloads or reads
the `.mat` file, chooses a grid resolution, selects train and test rows and writes `.npy` tensors,
which TorchLean then loads for training.

## Fourier Neural Operators

An FNO mixes information globally through Fourier modes, in addition to local pointwise layers. A
simplified FNO block is

$$
  v_{k+1}(x)
    =
    \sigma\!\left(
      W v_k(x)
      +
      \mathcal{F}^{-1}
        \left(R_\theta \cdot \mathcal{F}(v_k)\right)(x)
    \right).
$$

In this block:

- the pointwise term $Wv_k(x)$ mixes channels locally,
- the spectral term keeps a fixed set of Fourier modes and learns a linear map on them,
- the activation $\sigma$ makes the block nonlinear,
- a stack of blocks between a pointwise lift and a pointwise projection maps the initial field to
  the final field.

The example model is small:

```text
grid   = 32
width  = 8
modes  = 8
blocks = 1
```

With `modes = 8`, the spectral mask keeps the Fourier coefficients below 8 and those at least
`32 - 8`, 16 of the 32. The Burgers data are real-valued, so the Fourier arithmetic is real-split,
with separate real and imaginary tensors. CPU and GPU runs use the same full-spectrum model and
spectral parameter layout. Eager CUDA execution computes the transforms with cuFFT, and the other
interpreters use the per-axis rules `Tensor.rfft` and `Tensor.irfft`.

## Data and Training APIs

Python downloads and converts the data and plots the prediction CSV. Lean loads the tensors,
constructs the model and trains it. The relevant APIs are:

<div class="workflow-list">
  <a href="{{ '/blueprint/Machine-Learning-and-Training/Data-and-Loaders/' | relative_url }}">
    <span>01</span>
    <strong>Typed data loading</strong>
    <em>The <code>.npy</code> arrays become fixed-shape supervised samples: one grid input, one grid target.</em>
  </a>
  <a href="{{ '/docs/TorchLean/NN/Models/FNO.html' | relative_url }}">
    <span>02</span>
    <strong>Model shape contract</strong>
    <em>The FNO config fixes the grid, channel width, Fourier modes, block count, and parameter shapes.</em>
  </a>
  <a href="{{ '/blueprint/GPU-Execution-and-Kernel-Generation/GPU-Execution/' | relative_url }}">
    <span>03</span> <strong>Execution</strong> <em>The same spectral layer runs through cuFFT in
    eager CUDA execution and through the <code>Tensor.rfft</code> and <code>Tensor.irfft</code>
    rules on the other interpreters.</em>
  </a>
  <a href="{{ '/examples/verification/' | relative_url }}">
    <span>04</span>
    <strong>Lean checks</strong>
    <em>PINN residual bounds, finite certificates, and dataset enclosure checks can be reloaded and checked in Lean.</em>
  </a>
</div>

## Training the FNO

First, prepare a small training and test split:

```bash
python3 TorchLeanExamples/Data/prepare_fno1d_burgers.py \
  --download --grid 32 --ntrain 128 --ntest 32
```

This writes:

```text
data/real/fno/burgers_train_X.npy
data/real/fno/burgers_train_y.npy
data/real/fno/burgers_test_X.npy
data/real/fno/burgers_test_y.npy
data/real/fno/burgers_meta.json
```

Build TorchLean with CUDA support. On an AMD GPU, swap `-Kcuda=true` for `-Krocm=true` and use a
ROCm build of torch ([AMD ROCm]({{ '/installation/#amd-rocm' | relative_url }})). The trainer
commands keep `--device cuda` there too, since ROCm's torch shows the GPU as a `cuda` device:

```bash
scripts/lake.sh -Kcuda=true build
```

With the data ready, run the trainer:

```bash
scripts/lake.sh -Kcuda=true exe torchlean fno1d_burgers \
  --device cuda \
  --steps 700 \
  --lr 0.003 \
  --plot-csv data/real/fno/predictions.csv \
  --log data/real/fno/trainlog.json
```

A short run exercises the same path:

```bash
scripts/lake.sh -Kcuda=true exe torchlean fno1d_burgers \
  --device cuda --steps 50 --log false
```

The command prints the device path, grid and model constants, train and test rows, and loss
reports. With the default artifact paths, it also writes:

- `trainlog.json`: train/test MSE history with run metadata,
- `predictions.csv`: one held-out input, target final field, and predicted final field.

To plot the saved prediction beside its target:

```bash
python3 TorchLeanExamples/Data/plot_fno1d_burgers.py \
  --csv data/real/fno/predictions.csv
```

Source entrypoint:
[`TorchLeanExamples.Models.Operators.FNOBurgers`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Models/Operators/FNOBurgers.lean).

## Evaluating the FNO

The loss log records both training and held-out MSE. A falling training loss alone says little
about how well the operator predicts a new initial condition, and the prediction CSV compares the
predicted final field with the held-out target.

These measurements evaluate the trained FNO. The PINN checks below concern separate residual
expressions and datasets, so they don't certify this FNO training run.

## DeepONet

A deep operator network (Lu, Jin, Pang, Zhang and Karniadakis, 2021) learns an operator $$G$$ from
samples $$(u, y, G(u)(y))$$: the input function $$u$$ read at fixed sensor points, a query point $$y$$
and the output function's value there. A branch network maps the sensor values to features
$$b_k(u)$$, a trunk network maps the query point to features $$t_k(y)$$, and the prediction is

$$
G(u)(y) \approx \sum_{k < p} b_k(u)\, t_k(y) + b_0.
$$

`nn.deepONet branch trunk` takes the two networks as any models of the right shapes and reads a
batch `[rows, sensors + coordinates]`, each row the sensor values of one sample followed by its
query point. The inner products of all rows are one batched matrix product, and with `outputs`
channels the branch gives one block of features per channel against the shared trunk, as DeepXDE's
`split_branch` strategy does. The model is an ordinary `nn.Sequential`, so `Trainer.create` trains
it on the CPU or the GPU. For the antiderivative operator, with 100 sensor values of $$u$$ and one
coordinate:

```lean
def model : nn.Builder (nn.Sequential [64, 100 + 1] [64, 1]) := do
  let branch ← nn.mlp 100 40 { hiddenWidths := [40] } (batchShape := [64])
  let trunk ← nn.Sequential![nn.mlp 1 40 { hiddenWidths := [40] } (batchShape := [64]),
    nn.op .relu]
  pure (nn.deepONet branch trunk)
```

The test `TorchLeanTest.Models.EncoderDecoder` trains a DeepONet on the antiderivatives of
$$a \sin(\pi x) + c \cos(\pi x)$$ at 8 sensors.

## A PINN for a Poisson Problem

The second example trains from an equation rather than from simulated solution pairs. The problem
is

$$
  u''(x) = -2 \quad \text{on } [-1,1], \qquad u(-1) = u(1) = 0,
$$

whose exact solution is $1 - x^2$. A tanh MLP with one hidden layer of width 8 represents the field
$u_\theta$. Training never sees samples of the exact solution. It minimizes

$$
  \mathcal{L}(\theta)
    = \frac{1}{10}\sum_{i=1}^{5} r_i^2 + \frac{1}{4}\sum_{j=1}^{2} b_j^2,
  \qquad
  r_i = u_\theta''(x_i) + 2,
  \qquad
  b_j = u_\theta(\pm 1),
$$

half the mean squared equation residual at the five collocation points
$x_i \in \{-0.8, -0.4, 0, 0.4, 0.8\}$ plus half the mean squared boundary residual, with plain SGD
at learning rate `0.01`.

From the repository root:

```bash
scripts/lake.sh -Kcuda=false exe torchlean pinn 1
```

That's a one-step runtime check. Omit `1` for the example's 1,500-step training run (the count is a
positional argument, not a `--steps` flag). On the GPU, in a CUDA build:
`scripts/lake.sh -Kcuda=true exe torchlean pinn 1 --device cuda`. The command prints the initial
and final residual objective, intermediate losses every 50 steps, and predictions beside the exact
solution.

The objective is one program over the operators of whatever interpreter runs it.
`autograd.Model.jetRef` with the direction one given twice records the field, its first derivative
twice and its second derivative at the collocation points, the last of them $u_\theta''(x_i)$, so
the second derivative is made of recorded operations too. `nn.ObjectiveModule` runs the program on
an eager session, on the CPU or on the GPU, and its ordinary reverse pass differentiates the
residual and the boundary terms to every parameter; plain SGD (`optim.Optimizer.sgd`) updates the
state.

These sampled residuals and prediction comparisons are diagnostics, not a uniform PDE certificate.
For the complete example, see
[`TorchLeanExamples.Models.Operators.PINNPoisson`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Models/Operators/PINNPoisson.lean).

## Residual and Dataset Checks

The remaining checks return to Burgers' equation. Given a candidate solution $u_\theta(x,t)$, its
PDE residual is

$$
  r_\theta(x,t)
    =
    \partial_t u_\theta(x,t)
    +
    u_\theta(x,t)\,\partial_x u_\theta(x,t)
    -
    \nu\,\partial_{xx}u_\theta(x,t).
$$

In `TorchLeanExamples/Verification/PINN`, separate workflows check exported artifacts, independent
of the native training example above. Python can produce compact weights, PDE descriptions or
dataset samples, and Lean reloads those artifacts and checks the residual or dataset conditions.

The bundled `pinn_cert.json` in `TorchLeanExamples/Verification/PINN` demonstrates the simpler
residual $u_{xx}$ with fixed seed weights, not a trained Burgers solution. `pinn-cert` loads those
weights from the JSON's `model` entry, checks that every sample point lies in `pinn.domain`, and
recomputes the bounds. It runs without regenerating the certificate or training a model. Its
derivative-residual interval is roughly $[-25.65,25.65]$: matching those bounds checks replay, not
that the residual is close to zero.

`sample_dataset_1d.json` is a small illustrative dataset for the space-time path. Its labels are
not certified PDE solutions.

The small bundled examples run with:

```bash
python3 TorchLeanExamples/Verification/PINN/export_pinn_cert.py
scripts/lake.sh exe verify -- pinn-cert
scripts/lake.sh exe verify -- pinn-cli -- "u_t + u*u_x - 0.01*u_xx" 0.0 0.5 0.01
scripts/lake.sh exe verify -- pinn-dataset-check
```

For a Burgers-style training and export path on the Python side:

```bash
python3 TorchLeanExamples/Verification/PINN/train_pinn.py evolution \
  --steps 500 \
  --nu 0.01 \
  --pde-expr "u_t + u * u_x - nu * u_xx"
```

Use `train_pinn.py stationary` for a problem with two spatial coordinates. Both trainers export
checkpoints and TorchLean weight JSON. To convert an existing checkpoint or initialize a fresh
model, use `python3 TorchLeanExamples/Verification/PINN/train_pinn.py export --help`.
`import_burgers_shock_mat.py` in the same directory converts the external Burgers `.mat` dataset
to JSON.

When importing weights, set `meta.activation` to the activation used during training (the loader
accepts `tanh`, `relu` and `sin`/`sine`/`siren`). An absent metadata object or activation field
selects `tanh`, while malformed metadata and unsupported names reject the checkpoint. The loader
checks the name, but it can't establish that the name matches the model that produced the weights.

Certificates require a `pinn.pde` residual expression, such as `"uxx"` for $u_{xx}=0$.
Missing, null, or non-string expressions are rejected. The field holds the residual, not an
equation.

The three commands check different objects. `pinn-cert` recomputes the compact certificate's
residual intervals and compares them with the exported values. `pinn-cli` bounds a residual
expression over a small box, and the PDE parser accepts both compact names such as `uxx` and
subscript-style names such as `u_xx` and `u_t`, with `t` treated as the second input axis.
`pinn-dataset-check` checks whether initial, boundary, and supervised data values are contained in
the network output intervals. By default the dataset command is diagnostic and prints
contained/missed counts. With `--strict`, misses make the command fail.

## Related Sources

- [`TorchLeanExamples.Models.Operators.FNOBurgers`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Models/Operators/FNOBurgers.lean)
- [`TorchLean.NN.Models.FNO`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/NN/Models/FNO.lean)
- [`TorchLean.NN.Models.DeepONet`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/NN/Models/DeepONet.lean)
- [`TorchLeanExamples/Verification/PINN`](https://github.com/lean-dojo/TorchLean/tree/main/TorchLeanExamples/Verification/PINN)
- [`TorchLeanExamples.Verification.PINN.DatasetCheck`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Verification/PINN/DatasetCheck.lean)
