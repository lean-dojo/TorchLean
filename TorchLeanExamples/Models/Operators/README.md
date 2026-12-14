# Operator-learning examples

These examples train a physics-informed neural network (PINN) in Lean, fit a model with complex
parameters, and learn the 1D viscous Burgers operator with a Fourier neural operator (FNO).

## An example

```bash
scripts/lake.sh exe torchlean pinn
```

`PINNPoisson.lean` trains a tanh MLP with one hidden layer of width 8 on `u''(x) = -2` over
`[-1, 1]`, with `u(-1) = u(1) = 0`. The objective is half the mean squared equation residual plus
half the mean squared boundary residual, and plain SGD runs 1500 steps (`pinn 300` runs 300). It
needs no Python, no download and no solution labels: the exact solution `1 - x²` appears only in
the final report, which compares it with the prediction at seven points. In a CPU run the
objective falls from `2.324871` to `0.008627`, and the prediction at `x = -0.75` is `0.442554`
against the exact `0.4375`; `pinn --device cuda` prints the same values. These residuals and errors
are measured at the sample points only.

The objective is one program: `autograd.Model.jetRef` gives the field and its second input
derivative at the collocation points as operations of the session that runs it, and
`nn.ObjectiveModule` differentiates the residual to every parameter by its ordinary backward pass.
`--device cuda` runs all of it on the GPU. `jetRef` takes any input directions and any derivative
order; `autograd.Model.derivative` and `derivativeBackward` compute the same derivatives on the
host over dual scalars, the proved transforms that the tests compare it with.

## Building and using them

```bash
scripts/lake.sh exe torchlean complex_regression \
  --steps 50 --save-checkpoint /tmp/complex-regression.state
```

`ComplexRegression.lean` fits `z ↦ (2-i)*z + (1/2+3i/4)` at four points on the unit circle in
complex binary32. Parameters, predictions and the checkpoint are complex, and only the
squared-residual objective is real. `autograd.Complex.grad` differentiates it with respect to both
coordinates of every parameter, and `nn.sgdStep` updates them together. The command prints the
objective before and after, the fitted weight and bias, and the prediction at a held-out input.

`FNOBurgers.lean` learns the operator `u₀(x) ↦ u(x, T)` of the viscous Burgers equation on a fixed
periodic grid with `nn.fno`. Python downloads and reshapes the public `burgers_data_R10.mat` and
plots the prediction CSV, and the model, loss, optimizer and training loop are TorchLean code:

```bash
python3 TorchLeanExamples/Data/prepare_fno1d_burgers.py --download --grid 32 --ntrain 128 --ntest 32
scripts/lake.sh -Kcuda=true exe torchlean fno1d_burgers --device cuda \
  --steps 700 --lr 0.003 \
  --plot-csv data/real/fno/predictions.csv \
  --log data/real/fno/trainlog.json
python3 TorchLeanExamples/Data/plot_fno1d_burgers.py --csv data/real/fno/predictions.csv
```

The prepare script writes `burgers_{train,test}_{X,y}.npy` and `burgers_meta.json` under
`data/real/fno/`, where `fno1d_burgers` reads them by default. `nn.fno` takes any spatial rank and
batch shape. With its default `spectralPath := .automatic`, each spatial axis is transformed by
cuFFT in eager CUDA execution and by the rules `Tensor.rfft` and `Tensor.irfft` on the other
interpreters. `.denseReference` multiplies by the dense matrices `RealFFT.forwardMatrix` and
`RealFFT.inverseMatrix` instead. Both paths keep the same parameters and checkpoint layout.

These commands train and predict, and they emit no certificate. The PINN residual certificates are
in [`TorchLeanExamples/Verification/PINN`](../../Verification/PINN/README.md).

## Documentation

The module docstring of each file describes its model, data and references, and `nn.fno` is
documented in `TorchLean/NN/Models/FNO.lean`. [`../README.md`](../README.md) lists the other model
families.
