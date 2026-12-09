# PINN residual bounds

A physics-informed neural network (PINN, Raissi, Perdikaris and Karniadakis, arXiv:1711.10561)
is trained so that a PDE residual built from the network and its derivatives is small at sample
points. The commands here bound that residual on an input box, and `pinn-cert` replays a stored
bound and compares it with Lean's own.

## An example

From the repository root:

```bash
scripts/lake.sh exe verify -- pinn-cert
```

```text
Residual R(x) from PDE 'uxx': [-25.647900,25.647900]
u'(x-h)∈[-0.000000,4.488000], u'(x)∈[-0.000000,4.488000], u'(x+h)∈[-0.000000,4.488000]
u''(x-h)∈[-25.647900,25.647900], u''(x)∈[-25.647900,25.647900], u''(x+h)∈[-25.647900,25.647900]
...
PINN artifact replay matched Lean's recomputed residual bounds.
```

`pinn-cert` reads the bundled `pinn_cert.json` unless it's given a path, and prints the three lines
for each of its points 0.25, 0.5 and 0.75. Interval passes through the graph and its tangent graphs
enclose `u` and its first and second tangents along each axis, and a small PDE language combines
them into one residual interval, in host `Float` with each endpoint of a sum, difference or product
moved one binary64 value outward from the nearest result. We read the tangents as derivatives, and
no theorem relates a tangent graph to a derivative.

## Building and using it

- `Architecture.lean`: `PINN.Architecture`, its graph `Architecture.toGraph` and the
  `HiddenActivation` choices.
- `TorchLeanExamples/Verification/PINN.lean`: `referenceGraph` (two tanh layers of width 16), the
  tangent graphs of `Derivatives.ofGraph`, `axisDerivativeBounds`, `finiteDifferenceResidual?`,
  `parseCertificate` and `certTol`.
- `Certificate.lean`: the `pinn-cert` replay, with `parseCheckpoint` and `checkDomain`.
- `CLI.lean`: `pinn-cli`, with `parseFlags`, `prepare` (the tangent graphs a residual reads, once
  per model), `Prepared.boundsAt`, `residual` and `loadWeightsOrDefault`.
- `PDEAST.lean`: the residual language `PDEAST.Expr`, `ODE.AST.Arith` over the primitives `u`,
  `du` and `d2u` with no operation of `Op` (`isResidualOp`), evaluated by `ODE.AST.Arith.eval`.
- `PDEParse.lean`: `parseExpr`, which reads residual strings such as `"uxx + uyy"` with
  `ODE.AST.Arith.parse` of `../ODE/Parse.lean`.
- `ResidualAffine.lean`: CROWN bounds for `u` (`crownOutputBoundsNodewise`, `crownUBoundsBackward`).
- `Dataset.lean`: sample points (`Sample`), `loadSection` and `isWithin`.
- `DatasetCheck.lean`: `pinn-dataset-check`, with `loadGraph` and `checkSection`.
- `PyTorch/Load.lean`: `Checkpoint.ofJson?`, which reads a `layers.<i>.weight`/`.bias` state dict
  into one `LinearChain` (`TorchLean/NN/PyTorch/Import.lean`) with its activation;
  `Checkpoint.arch` reads the architecture off the chain.
- `PyTorch/Model.lean`: `Checkpoint.toGraph`, the `IR.Graph.mlp` graph of a loaded checkpoint's
  chain. The ODE checker's TorchLean model route lowers the same chain as a program.
- `train_pinn.py`: PyTorch training of a candidate network, saved as a state dict with its
  architecture and activation.
- `export_pinn_cert.py`: writes `pinn_cert.json` for a tanh network with fixed weights.
- `import_burgers_shock_mat.py`: turns the Burgers shock data of Raissi et al. into a dataset.
- `pinn_cert.json`: the bundled certificate, for the residual `uxx` on [0, 1].
- `sample_dataset_1d.json`: nine (x, t) points in collocation, initial, boundary and data sections.

The other two commands bound a residual at one box and check a network against data:

```bash
scripts/lake.sh exe verify -- pinn-cli -- "u_t + u*u_x - 0.01*u_xx" 0.0 0.5 0.01
scripts/lake.sh exe verify -- pinn-dataset-check
```

`pinn-cli` takes the residual, then a box center and radius: `x eps` for a network with one input,
`x y eps` for two. Write the second axis `t` or `y` (`u_t` and `u_y` name the same derivative).
Without `--weights PATH` it bounds `referenceGraph` with built-in parameters, and a weights file
that fails to load or has the wrong input size falls back to them with a warning.
`--method=ibp|crown-fwd|crown-bwd` picks the bound for `u` (`crown` means `crown-bwd`). With
`--split-depth=N` `CLI.residual` refines the bound with `Graph.Refinement.bound`: each split cuts a
piece at the computed cut `lo / 2 + hi / 2` of its widest axis among those where that cut lies
strictly inside, and at most 2^N pieces in 1D or 4^N in 2D cover the box. The cut is the midpoint
up to rounding: in binary64, with `δ` the least positive subnormal, `[δ, 5δ]` is cut at `2δ`, not
at `3δ`, and `[1, 1 + 2^-52]` is not cut, since its cut rounds to an endpoint. The hull of the
bounds of two halves is intersected with the bound of the piece they cut, is the bound alone when
that piece has none, and is replaced by it when the two are disjoint or a half has none.

`pinn-dataset-check` reads `sample_dataset_1d.json` unless it's given a path (first, or as
`--dataset=PATH`). It takes the first `--max` points (200) of each of the initial, boundary and
data sections and bounds the network on a box of radius `--eps` (0) around each `(x, t)`. It
counts the points whose `u` lies in the resulting interval, widened by `--tol` (1e-3) at each end:
the distances of `u` below the lower endpoint and above the upper one are compared with `--tol`
exactly, not through a rounded `lo - tol` or `hi + tol`. A lower endpoint `-∞` or an upper `+∞`
bounds nothing. A point with an infinite or NaN coordinate or `u`, and an `--eps` or `--tol` that
is negative, infinite or NaN, are input errors, with or without `--strict`. Without `--weights` it
uses `referenceGraph 2` with demonstration parameters. It prints one line per section, with the
largest distance of `u` from an interval's midpoint, and succeeds even when points miss, so add
`--strict` when a miss should fail the command. Success with `--strict` shows that each checked
point, the first `--max` of each section, lies in its interval widened by `--tol`; success without
it shows no containment. The count is a numerical comparison of the data with the network's
intervals, not a theorem about the network, and it says nothing about the PDE.

To train a network and bound its residual, then regenerate the bundled certificate:

```bash
python3 TorchLeanExamples/Verification/PINN/train_pinn.py evolution
scripts/lake.sh exe verify -- pinn-cli -- --weights=_external/pinn/checkpoints/pinn1d.json \
  "u_t + u*u_x - 0.01*u_xx" 0.0 0.5 0.01
python3 TorchLeanExamples/Verification/PINN/export_pinn_cert.py
```

`evolution` trains on `(x, t)` in [-1, 1] × [0, 1] for Burgers' equation with `nu = 0.01` and the
initial condition `-sin(πx)`, and writes `_external/pinn/checkpoints/pinn1d.json`. `stationary`
trains on `(x, y)` in [-1, 1]² with the residual `uxx + uyy` and writes `pinn2d.json` next to it.
`--pde-expr`, `--bc-expr`, `--hidden-widths` and `--activation` change the problem and the network.
`train_pinn.py export --in-dim 1 --out PATH` writes a freshly initialized 16-16 model, tanh unless
`--activation relu`, or the checkpoint of `--ckpt PATH` with the architecture and activation a
trainer saved in it. A bare state dict records no activation, so its export needs `--activation`.
The JSON writes each weight as its binary64 value, so a weight of any floating-point precision up
to binary64 reaches it without a further rounding; a checkpoint of other weights is refused. The
Lean import reads the numbers by `JsonNumber.toFloat`, which is not word-exact and reads a negative
zero as `+0.0`. Training needs PyTorch and certifies nothing. NumPy and SciPy are needed by
`import_burgers_shock_mat.py --mat PATH --out PATH`. Run all of these from the repository root,
since the scripts write `_external/pinn/checkpoints/` and `pinn_cert.json` by relative path.

## What acceptance means

A certificate's `model` must be a state dict with one input and one output, and every point of
`pinn.points` must lie in `pinn.domain`. Lean rebuilds the network and, for each point `x`, runs
IBP on boxes of radius `eps` around `x - h`, `x` and `x + h`. It compares the exported intervals
for `u`, the finite-difference residual and the `pinn.pde` residual with its own, within `certTol`
(1e-5). Its finite-difference residual is an outward enclosure of the second difference of the
three `u` intervals (`finiteDifferenceResidual?`), but the comparison doesn't require the exported
one to contain it. So acceptance is a numerical tolerance test and no proof: an accepted
certificate doesn't enclose the exact-real residual or bound the error of a PDE solution. IBP
bounds each tanh layer by [-1, 1], so the bundled file has `u` within ±2.8, and the division by
h² = 1e-4 widens the finite-difference residual to ±112000.

## Documentation

The module docstrings of `Certificate.lean` and `TorchLeanExamples/Verification/PINN.lean` give the
checker and the shared helpers. [`docs/VERIFY.md`](../../../docs/VERIFY.md#safety-verdicts) places
`pinn-cert` among the other verdicts, and [`../README.md`](../README.md) lists the other
verification examples.
