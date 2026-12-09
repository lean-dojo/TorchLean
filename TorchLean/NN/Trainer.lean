/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Model
public import TorchLean.NN.Sequential.Summary
public import TorchLean.NN.Models.FNO.Block -- shake: keep
public import TorchLean.NN.Models.Recurrent.Stack -- shake: keep
public import TorchLean.NN.Models.VQVAE.Autograd -- shake: keep
public import TorchLean.NN.Module -- shake: keep
public import TorchLean.NN.Trainer.Summary -- shake: keep

/-!
# Trainer

Create a trainer from a checked model, choose its loss and optimizer, then train or predict:

```lean
let trainer := Trainer.create model
  { objective := .mse
    optimizer := optim.adam { lr := 0.03 } }
let y0 ← trainer.predict x
let trained ← trainer.train data { steps := 200, samplesPerStep := 16, logEvery := 25 }
trained.printSummary
trained.save "model.state"
```

`trainer.train` and `trainer.open` accept `Tensor Float` values and execute in the scalar selected
by `arithmetic` and `precision`: binary32 by default, `Float32` for `native` or FloatLib's
`ExecFloat.Binary 8 23` for `ieee`. Results record that selection and read the values back to
`Float` exactly.

For a different scalar, `trainer.open (.cpu α)` keeps inputs, parameters, predictions, and
losses in `α` throughout a CPU session. Supply `initialState?` with typed state when initialization
must preserve digits beyond the model's stored seeded `Float` values. Both forms of
`trainer.open` return a `Trainer.Session`, for programs that drive the optimizer loop themselves.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean

namespace Trainer

universe u

/--
Runtime, device, arithmetic, and optimizer settings for a trainer or one training call.

The runtime fields (`backend`, which determines the device, `seed`, `showBackend`) are those of
`Session.Config`, which this record extends, so `{ runtime with optimizer := ... }` builds one
from a runtime configuration.

Example:
```lean
-- The defaults train on the CPU in Lean's `Float32`. `ieee` selects the bit-level reference
-- semantics, which helps decide whether a result is a rounding artifact.
def settings : Trainer.RunConfig :=
  { optimizer := optim.sgd { lr := 0.01, momentum := some 0.9 }
    arithmetic := .native
    backend := .maintained .cpu }
```
-/
structure RunConfig extends Session.Config where
  /-- Optimizer used unless a training call supplies another run configuration. -/
  optimizer : optim.Config := optim.sgd { lr := 0.01 }
  /--
  Arithmetic semantics selected by `trainer.open` and the managed training methods.

  `native` trains in Lean's `Float32` and `ieee` in FloatLib's `ExecFloat.Binary 8 23` at the
  default binary32 precision, and `Tensor Float` values are converted at the boundary. These
  methods reject `complex`, while `trainer.open (.cpu α)` runs in the scalar it is given.
  -/
  arithmetic : Arithmetic := .native
  /--
  The floating-point format of the run: `binary32` by default, `binary64`, `binary16`, or
  `bfloat16`. In `binary64`, `native` trains in Lean's `Float` on the CPU and in binary64 tensors
  on CUDA, and `ieee` in FloatLib's `ExecFloat.Binary 11 52`. In `binary16` and `bfloat16`,
  `native` trains in `Half` or `BFloat16` on the CPU and in ATen `float16` or `bfloat16` tensors
  on CUDA, and `ieee` in `ExecFloat.Binary 5 10` or `ExecFloat.Binary 8 7`. Every value,
  parameters and optimizer moments included, is stored in the format, with no wider master copy;
  `mixed` adds one. Optimizer settings must survive rounding to the format: binary16 needs an Adam
  `eps` of about `1e-4` rather than `1e-8`, and bfloat16 a second `betas` coefficient of at most
  `0.996`, since `0.999` rounds to one. The reproducible matrix product and SOAP's QR factorization
  support binary32 and binary64 only.
  -/
  precision : Precision := .binary32

/--
Model-independent options accepted by `Trainer.create`: the run settings of `RunConfig` and the
training objective.

Managed training runs in the scalar that `arithmetic` and `precision` select and exchanges `Float`
values with the caller, while `trainer.open (.cpu α)` keeps the scalar it is given in the session
and its finished result.
-/
structure Config (input output : Shape) extends RunConfig where
  /-- The target that the objective compares the model output with (`autograd.Model.Target`): a
  tensor of the output's shape by default, or class indices (`.labels`), which the trainer passes
  to the loss as data and never converts to the scalar type. -/
  target : autograd.Model.Target := .value output
  /-- Training objective attached to this trainer, a loss on the model output and `target`
  (`autograd.Model.Loss`). Against the default target it is mean squared error by default; a
  `labels` target has no default, so its configuration names its loss.

  Example:
  ```lean
  -- Regression scores a prediction against a target tensor.
  def regression : autograd.Model.Loss [1] (.value [1]) := .mse

  -- Classification needs the axis the logits live on, here the only axis of a ten-class output.
  def classification : autograd.Model.Loss [10] (.value [10]) := .crossEntropy 0

  -- Class indices of a batch of four samples, each with three classes.
  def labels : Trainer.Config [4, 2] [4, 3] :=
    { target := .labels [4] [] 3, objective := .crossEntropy 1 }
  ```
  -/
  objective : autograd.Model.Loss output target := by exact .mse

end Trainer

/--
A checked model together with its loss against `target`, runtime settings and initialization seed.
Its samples have targets of `target`'s shape (`autograd.Model.Target.Sample`): tensors of the
output's shape by default, or class indices.

`Trainer.create` builds one, and its dot-notation methods cover prediction, training and model
inspection.
-/
structure Trainer (input output : Shape)
    (target : autograd.Model.Target := .value output) where
  /-- Checked TorchLean model. -/
  model : TorchLean.nn.Sequential input output
  /-- Supervised objective used by `train`. -/
  objective : autograd.Model.Loss output target
  /-- Runtime, backend-contract, and optimizer choices carried by this trainer. When
  `Trainer.create` received a `TorchLean.nn.Builder`, its `seed` initialized the model, and changing
  the seed afterwards does not rebuild it. -/
  runtime : Trainer.RunConfig := {}

namespace Trainer

/-- Structured checked-model summary for this trainer. -/
def summary {σ τ : Shape} {target : autograd.Model.Target}
    (trainer : TorchLean.Trainer σ τ target) : Except String nn.ModelSummary :=
  nn.summary trainer.model

/-- Print the checked-model summary under a caller-chosen heading. -/
def printSummary {σ τ : Shape} {target : autograd.Model.Target}
    (trainer : TorchLean.Trainer σ τ target)
    (label : String := "model") : IO Unit := do
  IO.println s!"{label}:"
  let details ← IO.ofExcept trainer.summary
  IO.println details

end Trainer

end TorchLean
