/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean perceptron --device cpu
-/

module

public import TorchLean.NN.Models.Perceptron
public import TorchLeanExamples.Models.Classical.Fit

/-!
# Perceptron

`nn.perceptron 2` trained with the perceptron criterion `Loss.hinge (margin := 0)` by SGD on 16
points of the plane labelled by the side of the line `x₁ + 2 x₂ = 1/2` they lie on, each at least
`0.25` from it. The data is linearly separable, so the criterion falls to zero.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Classical.Perceptron
open TorchLean

/-- The 16 points `(i/2 - 1, j/2 - 1)` of a 4 × 4 grid, labelled `-1` above the line
`x₁ + 2 x₂ = 1/2` and `1` below it, shifted from it by a margin `0.25` along `x₂`. -/
def samples : Array (Sample.Supervised Float [2] [1]) :=
  (Array.range 16).map fun index =>
    let x₁ := (index % 4).toFloat / 2 - 1
    let x₂ := (index / 4).toFloat / 2 - 1
    let label : Float := if x₁ + 2 * x₂ > 0.5 then -1 else 1
    { input := Tensor.ofFn ![x₁, x₂ - 0.25 * label], target := Tensor.ofFn ![label] }

/-- The perceptron criterion, the hinge loss at margin zero, as the trainer objective. -/
def objective : autograd.Model.Loss [1] (.value [1]) :=
  .custom "perceptron criterion" fun {_} _ _ => fun {_} _ _ => fun scores labels =>
    Loss.hinge scores labels (margin := 0)

/-- The trainer: `nn.perceptron 2`, SGD at rate `0.5`. -/
def trainer (runtime : Trainer.RunConfig) : TorchLean.Trainer [2] [1] :=
  Trainer.create (nn.perceptron 2) { runtime with objective }

/-- Default run settings: SGD at rate `0.5`, seed `0`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.sgd { lr := 0.5 } }

/-- Train for 40 full-batch steps and print the loss. -/
def main (args : List String) : IO Unit :=
  Fit.main "perceptron" runConfig 40 trainer samples args

end TorchLeanExamples.Models.Classical.Perceptron
