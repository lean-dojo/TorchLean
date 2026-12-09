/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Loss
public import TorchLean.NN.Tape.RealNode.Arm

/-!
# Squared error tape node

The tape node `LawfulNode.mseLoss` is the arm node `LawfulNode.ofArm` of `Op.mseLoss` over `ℝ` on
two context entries, at either reduction, with the derivative from the certificate
`Op.mseLoss_backward_eq_adjoint` as its JVP. Its value is the scalar `Tensor.mseLoss`, and
`LawfulNode.mseLossFDeriv` proves from the same certificate that its JVP is the Fréchet derivative
of its value at every point. Over `ℝ` that value is the squared Euclidean distance of the two
tensors over their number of entries (`Tensor.mseLoss_eq_norm_sq_div`).
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

noncomputable section

/-- Over `ℝ`, `Tensor.mseLoss a b` is `‖toVec a - toVec b‖ ^ 2 / meanDenominator s`, the squared
Euclidean distance of the two tensors over their number of entries. -/
theorem Tensor.mseLoss_eq_norm_sq_div {s : Shape} (a b : Tensor ℝ s) :
    Tensor.mseLoss a b =
      ‖toVec a - toVec b‖ ^ 2 / (meanDenominator s : ℝ) := by
  have hsub : toVec (a - b) = toVec a - toVec b := map_sub (Tensor.toVecₗᵢ s) a b
  rw [Tensor.mseLoss_of_isFinite a b (Context.isFinite_real _), Context.divNat_real, ← hsub,
    ← real_inner_self_eq_norm_sq]
  congr 1
  exact (Tensor.dot_eq_repDotProduct (a - b) (a - b)).trans (dot_eq_inner_toVec (a - b) (a - b))

namespace Tape.LawfulNode

/--
Squared error loss node: the rule of `Op.mseLoss reduction` over `ℝ` at the context entries `yhat`
and `target`, the mean by default. Its value is the scalar `Tensor.mseLoss yhat target reduction`,
a cotangent `δ` pulls back to `Tensor.mseLossBackward yhat target reduction` scaled by `δ` at
`yhat` and to its negation at `target`, and its JVP is the derivative of the arm's forward map
given by `Op.mseLoss_backward_eq_adjoint`.
-/
def mseLoss {Γ : List Shape} {s : Shape} (yhat target : Idx Γ s)
    (reduction : Loss.Reduction := .mean) :
    LawfulNode (α := ℝ) Unit Γ Shape.scalar :=
  ofArm (Op.mseLoss (s := s) reduction) rfl (yhat, target, ())
    (Op.Rule.adjoint_of_cert (ins := [.value _, .value _]) (fun g => WithLp.toLp 2 (g.1, g.2.1))
      fun xs δ => ⟨(Op.mseLoss_backward_eq_adjoint reduction xs.1 xs.2.1 δ).1.hasFDerivAt,
        (Op.mseLoss_backward_eq_adjoint reduction xs.1 xs.2.1 δ).2⟩)

/-- `FDerivCorrect` for `mseLoss`: at every point the forward map of the node has a Fréchet
derivative, and the JVP of the node is that derivative. -/
def mseLossFDeriv {Γ : List Shape} {s : Shape} (yhat target : Idx Γ s)
    (reduction : Loss.Reduction := .mean) :
    Tape.NodeData.FDerivCorrect (mseLoss (Γ := Γ) (s := s) yhat target reduction).toNodeData () :=
  NodeData.FDerivCorrect.ofArm
    ((WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.toContinuousLinearMap.comp
      ((CtxVec.getTensorCLM yhat).prod (CtxVec.getTensorCLM target))) fun p δ =>
    ⟨(Op.mseLoss_backward_eq_adjoint reduction p.fst p.snd δ).1.hasFDerivAt,
      (Op.mseLoss_backward_eq_adjoint reduction p.fst p.snd δ).2⟩

end Tape.LawfulNode

end

end TorchLean
