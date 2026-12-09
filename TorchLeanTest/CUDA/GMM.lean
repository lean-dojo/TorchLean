/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLeanTest.Harness.CUDA
public import TorchLeanTest.Models.GMM

/-!
# Gaussian mixtures on CUDA

`GMM.scores` recorded on an eager session on LibTorch's CUDA backend, where `Float` is float64. For
the mixtures over two and three features of `TorchLeanTest.Models.GMM`, the scores and their VJP at
that test's upstream, with respect to the weights, the means, the covariances and the input, agree
with a CPU session within `1e-12`, and the CPU session agrees with the typed graph within `1e-12`.
EM has no device route: its M-step is host tensor code on the responsibilities.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.GMM
open Harness.Gradient (assertTensorApprox)

open TorchLean
open TorchLeanTest.Models.GMM

/-- The scores of a mixture at a point and their VJP at `upstream` with respect to the weights, the
means, the covariances and the input, recorded on `session` after resetting its tape. -/
def scoresOn {d : Nat} (session : Session Float) (mixture : TorchLean.GMM Float 2 d)
    (x : Tensor Float [d]) :
    IO (Tensor Float [2] × TensorPack Float (TorchLean.GMM.parameterShapes 2 d ++ [[d]])) := do
  session.resetTape
  let weights ← session.input mixture.weights (requiresGrad := true)
  let means ← session.input mixture.means (requiresGrad := true)
  let covariances ← session.input mixture.covariances (requiresGrad := true)
  let input ← session.input x (requiresGrad := true)
  let scores ← (TorchLean.GMM.scores (m := SessionM Float) (α := Float)
    weights means covariances input).run session
  let grads ← session.backwardDenseAll scores upstream
  pure (← session.getValue scores,
    .cons (← Session.grad grads weights) <| .cons (← Session.grad grads means) <|
      .cons (← Session.grad grads covariances) <| .cons (← Session.grad grads input) .nil)

/-- Throw unless each pair of tensors of two packs is within `1e-12`. -/
def assertPackClose (label : String) :
    {ss : List Shape} → TensorPack Float ss → TensorPack Float ss → (position : Nat) → IO Unit
  | [], .nil, .nil, _ => pure ()
  | _ :: _, .cons x xs, .cons y ys, position => do
      assertTensorApprox s!"{label}: argument {position}" x y (tol := 1e-12)
      assertPackClose label xs ys (position + 1)

/-- The scores and their VJP on CUDA match a CPU session, which matches the typed graph. -/
def check {d : Nat} (label : String) (mixture : TorchLean.GMM Float 2 d) (x : Tensor Float [d]) :
    IO Unit := do
  let cuda ← Session.create (α := Float) { backend := .maintained .cuda }
  let cpu ← Session.create (α := Float) { backend := .maintained .cpu }
  let (scores, gradients) ← scoresOn cuda mixture x
  let (scores', gradients') ← scoresOn cpu mixture x
  assertTensorApprox s!"GMM {label} scores on CUDA" scores scores' (tol := 1e-12)
  assertPackClose s!"GMM {label} VJP on CUDA" gradients gradients' 0
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.GMM.parameterShapes 2 d) (inputShapes := [[d]])
    (TorchLean.GMM.scoresProgram 2 d)
  let (graphGradients, graphScores) ← IO.ofExcept
    (graph.vjpChecked (arguments mixture x) () upstream)
  assertTensorApprox s!"GMM {label} scores, CPU session vs graph" scores'
    graphScores (tol := 1e-12)
  assertPackClose s!"GMM {label} VJP, CPU session vs graph" gradients' graphGradients 0

/-- Both mixtures. -/
def run : IO Unit := do
  check "two features" two twoInput
  check "three features" three threeInput
  IO.println "gmm (cuda): scores and their VJP match the CPU: ok"

end TorchLeanTest.CUDA.GMM
