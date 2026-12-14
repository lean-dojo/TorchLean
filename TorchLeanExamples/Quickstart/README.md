# Quickstart

Start with a tensor, differentiate a function of it, then train a small MLP. You can run all three
examples on the CPU without downloading a dataset.

| File | Role |
| --- | --- |
| `Tensors.lean` | Literals, shapes, element types, conversion, reshape. |
| `Autograd.lean` | `autograd.grad` for tensor functions, `autograd.Model.grad` for models. |
| `MLP.lean` | Model, dataset, `Trainer.create`, `trainer.train`, prediction. |
| `CustomOps.lean` | Your own operators with `custom_op`, as tensor functions and as layers. |
| `TypedTraining.lean` | SGD in binary128 on one typed graph kept across steps. |
| `TorchLeanExamples/Quickstart.lean` | Shape guarantees, small lemmas about the API, and derivative formulas proved with the `autograd` tactic. |

The table is in reading order. After one pass from top to bottom, each file stands on its own.

## An example

`MLP.lean` trains a `2 -> 8 -> 1` ReLU network on 25 grid points held in memory:

```lean
let trainer := Trainer.create model
  { runtime with
      objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := seed }
let trained ← trainer.train dataset { steps := steps, logEvery := 25 }
trained.printSummary
```

Call `autograd` when a derivative is the answer, and `Trainer` when updated parameters are.
`Trainer` adds optimizer state, gradient accumulation, device selection, logging and checkpoints to
the same gradients.

## Building and running them

The first three files are commands, and they run on CPU:

```bash
scripts/lake.sh exe torchlean quickstart_tensors
scripts/lake.sh exe torchlean quickstart_autograd
scripts/lake.sh exe torchlean quickstart_mlp --steps 20
```

`quickstart_mlp` also takes `--seed S` and the runtime flags `--arithmetic native|ieee`,
`--device cpu|cuda` and `--show-backend`. Training runs in binary32 (`Float32`, or FloatLib's
`Binary32` with `--arithmetic ieee`) even though the signatures say `Tensor Float`, and the summary
line prints which scalar ran.

`scripts/lake.sh exe torchlean quickstart_custom_ops` declares softsign and a gate of two
arguments with `custom_op`, runs them on tensors and trains a model that holds both as layers. In a
GPU build (`-Kcuda=true` or `-Krocm=true`), `--device cuda` runs the gate on its generated GPU
kernel and softsign, whose `abs` the kernel language doesn't have, on the GPU tape.

`TypedTraining.lean` has no command: open it in Lean and evaluate `#eval run` inside its namespace.
`scripts/lake.sh build TorchLeanExamples.Quickstart` checks the proofs of
`TorchLeanExamples/Quickstart.lean`.

## Documentation

[`TorchLean/NN/Autograd`](../../TorchLean/NN/Autograd/README.md) maps the autograd operations, and
`TorchLeanExamples/DeepDives/AutogradTransforms.lean` (`scripts/lake.sh exe torchlean
autograd_transforms`) runs repeated and mixed derivatives with `autograd.Model.derivative`. The
[PINN example](../Models/Operators/PINNPoisson.lean) trains through such a derivative inside its
objective, with `autograd.Model.jetRef`, on the CPU or the GPU. The [guide](https://lean-dojo.github.io/TorchLean/blueprint/)
explains the library, and the [widget gallery](../DeepDives/WidgetGallery.lean) has editor panels.
