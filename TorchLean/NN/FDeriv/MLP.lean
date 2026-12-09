/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Analysis.InnerProductSpace.Calculus
public import TorchLean.NN.FDeriv.Params
public import TorchLean.NN.Models.MLP
public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Elementwise.Real
public import TorchLean.Tensor.Layers.Loss

/-!
# Two-layer MLP with MSE loss

For the 2-layer MLP `TorchLean.Vec.mlp l1 l2` (Linear → ReLU → Linear) and the loss
`TorchLean.Tensor.mseLoss`, the backprop formulas, parameter gradients included, are
adjoints of the Fréchet derivative `fderiv` over `ℝ`. Weights vary in the inner product space
`Tensor ℝ [m, n]` with the Frobenius inner product, so their gradients are the outer products
`TorchLean.Linear.batchBackwardWeight []`. Biases vary as Euclidean vectors `b` and enter a layer as
`vectorOfVec b`. The output gradient is `TorchLean.Tensor.mseLossBackward`
(`Tensor.adjoint_fderiv_mseLoss`), the input gradient of a linear layer is the adjoint of its
weight (`Linear.vectorToVec_backwardInput_eq_adjoint`), and the parameter and input gradients of
the network are `Vec.mlp_mseLoss_grad_secondWeight`, `Vec.mlp_mseLoss_grad_secondBias`,
`Vec.mlp_mseLoss_grad_firstWeight_of_ne_zero`, `Vec.mlp_mseLoss_grad_firstBias_of_ne_zero` and
`Vec.mlp_mseLoss_grad_input_of_ne_zero`.

ReLU is not differentiable at 0, so the theorems for the first layer and for the input assume that
every pre-activation coordinate is nonzero. The gradient of a scalar loss `ℓ` at `y` is
`(fderiv ℝ ℓ y).adjoint 1`, the vector-Jacobian product with seed `1`.

`TorchLean.Vec.mlp_vectorToVec` identifies `Vec.mlp` with the specification forward
`TorchLean.MLP.forward`. The last section ties these to the executable model's input VJP:
`MLP.vjpOp_eq_adjointOp` proves that `TorchLean.MLP.vjpOp` is the certified `Tape.AdjointOp.mlp`,
and `MLP.vjpOp_backward_eq_fderiv` that its backward is the adjoint of the derivative of `Vec.mlp`.
The parameter gradients of the model come from the autograd tape.

## PyTorch correspondence
- MLP building blocks: `torch.nn.Linear`, `torch.nn.functional.relu`.
  https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
  https://pytorch.org/docs/stable/generated/torch.nn.functional.relu.html
- MSE loss reference behavior:
  https://pytorch.org/docs/stable/generated/torch.nn.MSELoss.html
- Backward as the adjoint of the derivative is the Jacobian-transpose rule of PyTorch autograd:
  https://pytorch.org/docs/stable/autograd.html
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open scoped BigOperators

noncomputable section

/-- `Vec.reluDerivCLM x` scales coordinate `i` by the ReLU derivative mask at `x i`. -/
theorem Vec.reluDerivCLM_apply {n : Nat} (x dx : Vec n) (i : Fin n) :
    (reluDerivCLM (n := n) x) dx i = dx i * Activation.reluDeriv (x i) := rfl

/-- `Vec.reluDerivCLM x` is symmetric for the Euclidean inner product, because it is a diagonal
scaling of `ℝⁿ`. -/
theorem Vec.reluDerivCLM_inner {n : Nat} (x dx δ : Vec n) :
    inner ℝ ((reluDerivCLM (n := n) x) dx) δ = inner ℝ dx ((reluDerivCLM (n := n) x) δ) := by
  classical
  simp [inner_eq_sum_mul, reluDerivCLM_apply, mul_assoc, mul_left_comm, mul_comm]

/-- `Vec.reluDerivCLM x` is self-adjoint: its adjoint sends `δ` to `reluDerivCLM x δ`. -/
theorem Vec.reluDerivCLM_adjoint_apply {n : Nat} (x δ : Vec n) :
    (reluDerivCLM (n := n) x).adjoint δ = (reluDerivCLM (n := n) x) δ := by
  apply ext_inner_left ℝ
  intro dx
  rw [ContinuousLinearMap.adjoint_inner_right]
  exact reluDerivCLM_inner x dx δ

/-- On Euclidean vectors `Tensor.relu` is `Vec.relu`. -/
theorem Tensor.vectorToVec_relu {n : Nat} (z : Tensor ℝ [n]) :
    vectorToVec (Tensor.relu z) = Vec.relu (vectorToVec z) := by
  ext i
  simp [Tensor.relu, Vec.relu, Vec.elemwise, vectorToVec_ofLp]

/-- On Euclidean vectors `Vec.mlp` is the specification forward `MLP.forward`. -/
theorem Vec.mlp_vectorToVec {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim) (l2 : Linear ℝ hidDim outDim) (x : Tensor ℝ [inDim]) :
    mlp l1 l2 (vectorToVec x) = vectorToVec (MLP.forward l1 l2 x) := by
  simp only [mlp, MLP.forward]
  rw [Linear.vectorToVec_forward l2, Tensor.vectorToVec_relu, Linear.vectorToVec_forward l1]

/-- On Euclidean vectors the input gradient `Linear.backwardInput W δ` is the adjoint of the map
`x ↦ W x` applied to `δ`, so it computes `Wᵀ δ`. -/
theorem Linear.vectorToVec_backwardInput_eq_adjoint {inDim outDim : Nat}
    (W : Tensor ℝ [outDim, inDim]) (δ : Tensor ℝ [outDim]) :
    vectorToVec (Linear.backwardInput (inDim := inDim) (outDim := outDim) W δ)
      =
    (Matrix.toEuclideanLin (Tensor.matrixEquiv ℝ outDim inDim W)).toContinuousLinearMap.adjoint
      (vectorToVec δ) := by
  classical
  let A : Vec inDim →L[ℝ] Vec outDim :=
    (Matrix.toEuclideanLin (Tensor.matrixEquiv ℝ outDim inDim W)).toContinuousLinearMap
  let u : Vec inDim := vectorToVec (Tensor.contract δ W _ _ [inDim] .vecmat)
  let v : Vec inDim := A.adjoint (vectorToVec δ)
  have hforall : ∀ dxV : Vec inDim, inner ℝ dxV u = inner ℝ dxV v := by
    intro dxV
    have hdot := Tensor.dot_contract_matvec (W := W) (dLdy := δ) (dx := vectorOfVec dxV)
    have hinner :
        inner ℝ (vectorToVec δ)
            (vectorToVec (Tensor.contract W (vectorOfVec dxV) _ _ [outDim] .matvec))
          =
        inner ℝ (vectorToVec (Tensor.contract δ W _ _ [inDim] .vecmat)) dxV := by
      simpa [dot_eq_inner_vectorToVec, vectorToVec_vectorOfVec] using hdot
    have hAx : vectorToVec (Tensor.contract W (vectorOfVec dxV) _ _ [outDim] .matvec) = A dxV := by
      simpa [A] using
        vectorToVec_contract_matvec (m := outDim) (n := inDim) (A := W) (v := vectorOfVec dxV)
    calc
      inner ℝ dxV u = inner ℝ u dxV := real_inner_comm _ _
      _ = inner ℝ (vectorToVec δ) (A dxV) := by
        have hsymm := hinner.symm
        rw [hAx] at hsymm
        exact hsymm
      _ = inner ℝ (A dxV) (vectorToVec δ) := real_inner_comm _ _
      _ = inner ℝ dxV v :=
        (ContinuousLinearMap.adjoint_inner_right (A := A) (x := dxV) (y := vectorToVec δ)).symm
  have huv : u = v := ext_inner_left ℝ hforall
  exact huv

/-- The MSE `y ↦ Tensor.mseLoss (vectorOfVec y) t` against a fixed target `t` has Fréchet
derivative `(2 / n) • innerSL ℝ (y - vectorToVec t)` at `y`. -/
theorem Tensor.hasFDerivAt_mseLoss {n : Nat} (t : Tensor ℝ [n]) (y : Vec n) :
    HasFDerivAt (fun y : Vec n => Tensor.mseLoss (vectorOfVec y) t)
      ((2 / (n : ℝ)) • (innerSL ℝ (y - vectorToVec t))) y := by
  have hsub : ∀ y : Vec n, vectorToVec (vectorOfVec y - t) = y - vectorToVec t := by
    intro y
    ext i
    simp [vectorToVec_ofLp, Tensor.sub_def, getScalar_vectorOfVec]
  -- Over `ℝ` the loss is `‖y - t‖² / n`, and the empty case `n = 0` divides by one.
  have hfun : (fun y : Vec n => Tensor.mseLoss (vectorOfVec y) t) =
      fun y : Vec n => ((n : ℝ)⁻¹) * ‖y - vectorToVec t‖ ^ 2 := by
    funext y
    rw [Tensor.mseLoss_of_isFinite (vectorOfVec y) t (Context.isFinite_real _),
      Context.divNat_real]
    change Tensor.dot (vectorOfVec y - t) (vectorOfVec y - t) /
        ((Tensor.meanDenominator [n] : Nat) : ℝ) = _
    rw [Tensor.dot_eq_repDotProduct, dot_eq_inner_vectorToVec, hsub, real_inner_self_eq_norm_sq]
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn
      have h0 : y - vectorToVec t = 0 := by
        ext i
        exact absurd i.isLt (Nat.not_lt_zero _)
      simp [h0]
    · rw [Tensor.meanDenominator_of_size_pos (s := [n]) (by rw [Shape.size_vector]; exact hn),
        Shape.size_vector, div_eq_inv_mul]
  rw [hfun]
  apply (((hasFDerivAt_id y).sub_const (vectorToVec t)).norm_sq.const_mul (n : ℝ)⁻¹).congr_fderiv
  ext z
  simp [div_eq_mul_inv, mul_assoc, mul_comm]

/-- The adjoint of the MSE derivative `(2 / n) • innerSL ℝ (y - vectorToVec t)` sends the seed `1`
to the MSE gradient `vectorToVec (Tensor.mseLossBackward (vectorOfVec y) t)`. -/
theorem Tensor.adjoint_one_eq_mseLossBackward {n : Nat} (t : Tensor ℝ [n]) (y : Vec n) :
    ((2 / (n : ℝ)) • innerSL ℝ (y - vectorToVec t)).adjoint (1 : ℝ) =
      vectorToVec (Tensor.mseLossBackward (vectorOfVec y) t) := by
  have hinner : (ContinuousLinearMap.adjoint ((innerSL ℝ) (y - vectorToVec t))) (1 : ℝ) =
      y - vectorToVec t := by
    simpa using congrArg (fun f => f (1 : ℝ))
      (ContinuousLinearMap.adjoint_innerSL_apply (𝕜 := ℝ) (x := y - vectorToVec t))
  have hgrad : vectorToVec (Tensor.mseLossBackward (vectorOfVec y) t) =
      (2 / (n : ℝ)) • (y - vectorToVec t) := by
    ext i
    have hn : Tensor.meanDenominator [n] = n := by
      rw [Tensor.meanDenominator_of_size_pos (s := [n])
        (by rw [Shape.size_vector]; exact i.pos), Shape.size_vector]
    simp [Tensor.mseLossBackward, Tensor.sub_def, hn]
    ring
  calc
    ((2 / (n : ℝ)) • innerSL ℝ (y - vectorToVec t)).adjoint (1 : ℝ)
        = (2 / (n : ℝ)) • (innerSL ℝ (y - vectorToVec t)).adjoint (1 : ℝ) := by
          simp
    _ = (2 / (n : ℝ)) • (y - vectorToVec t) := by
          rw [hinner]
    _ = vectorToVec (Tensor.mseLossBackward (vectorOfVec y) t) := hgrad.symm

/-- The MSE gradient is the adjoint of the MSE derivative at `y` applied to the seed `1`:
`(fderiv ℝ ℓ y).adjoint 1 = vectorToVec (Tensor.mseLossBackward (vectorOfVec y) t)`. -/
theorem Tensor.adjoint_fderiv_mseLoss {n : Nat} (t : Tensor ℝ [n]) (y : Vec n) :
    (fderiv ℝ (fun y : Vec n => Tensor.mseLoss (vectorOfVec y) t) y).adjoint (1 : ℝ) =
      vectorToVec (Tensor.mseLossBackward (vectorOfVec y) t) := by
  rw [(hasFDerivAt_mseLoss t y).fderiv]
  exact adjoint_one_eq_mseLossBackward t y

/-- Reverse-mode chain rule for a scalar composite `g ∘ f`: the adjoint of its derivative applied to
the seed `1` is `f'.adjoint (g'.adjoint 1)`. -/
theorem adjoint_fderiv_comp_apply_one
    {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]
    {f : E → F} {g : F → ℝ}
    {f' : E →L[ℝ] F} {g' : F →L[ℝ] ℝ} {x : E}
    (hf : HasFDerivAt f f' x) (hg : HasFDerivAt g g' (f x)) :
    (fderiv ℝ (fun x => g (f x)) x).adjoint (1 : ℝ) = f'.adjoint (g'.adjoint (1 : ℝ)) := by
  change (fderiv ℝ (g ∘ f) x).adjoint (1 : ℝ) = _
  rw [(hg.comp x hf).fderiv, ContinuousLinearMap.adjoint_comp]
  rfl

section

variable {inDim hidDim outDim : Nat}
variable (l1 : Linear ℝ inDim hidDim) (l2 : Linear ℝ hidDim outDim)
variable (x : Vec inDim) (t : Tensor ℝ [outDim])

/-!
The intermediate values follow textbook backprop. The pre-activation `z₁ = W₁ x + b₁` is
`Vec.affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x`, the hidden
activation `a₁` is `Vec.relu z₁`, and the network output `y = W₂ a₁ + b₂` is `Vec.mlp l1 l2 x`.
A weight slice replaces the `weight` of its layer and is differentiated at that layer's weight.
A bias slice sets the bias of its layer to `vectorOfVec b` and is differentiated at `vectorToVec` of
that layer's bias.
-/

/-- The network output has Fréchet derivative `Vec.matApplyLin a₁` with respect to the
second-layer weight `l2.weight`, the linear map that sends `dW2` to `dW2 a₁`. -/
theorem Vec.hasFDerivAt_mlp_secondWeight :
    HasFDerivAt (fun W2 : Tensor ℝ [outDim, hidDim] => mlp l1 { l2 with weight := W2 } x)
      (matApplyLin (m := outDim) (n := hidDim)
        (relu (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x)))
      l2.weight := by
  let L2 := matApplyLin (m := outDim) (n := hidDim)
    (relu (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x))
  have hfun :
      (fun W2 : Tensor ℝ [outDim, hidDim] => mlp l1 { l2 with weight := W2 } x) =
        fun W2 : Tensor ℝ [outDim, hidDim] => L2 W2 + vectorToVec l2.bias := by
    funext W2
    rfl
  rw [hfun]
  exact L2.hasFDerivAt.add_const (vectorToVec l2.bias)

/-- The gradient of the loss `Tensor.mseLoss (vectorOfVec y) t` with respect to
`l2.weight` is `∂L/∂W2 = (∂L/∂y) ⊗ a₁`, the outer product `Linear.batchBackwardWeight []` of the
output gradient `Tensor.mseLossBackward` and the hidden activation `a₁`. -/
theorem Vec.mlp_mseLoss_grad_secondWeight :
    (fderiv ℝ (fun W2 : Tensor ℝ [outDim, hidDim] =>
        Tensor.mseLoss (vectorOfVec (mlp l1 { l2 with weight := W2 } x)) t)
        l2.weight).adjoint (1 : ℝ)
      =
    Linear.batchBackwardWeight []
      (vectorOfVec
          (relu (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x)))
      (Tensor.mseLossBackward (vectorOfVec (mlp l1 l2 x)) t) := by
  have hcomp : (fderiv ℝ (fun W2 : Tensor ℝ [outDim, hidDim] =>
        Tensor.mseLoss (vectorOfVec (mlp l1 { l2 with weight := W2 } x)) t)
        l2.weight).adjoint (1 : ℝ) =
      (matApplyLin (m := outDim) (n := hidDim)
        (relu (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias)
          x))).adjoint
        (((2 / (outDim : ℝ)) • innerSL ℝ (mlp l1 l2 x - vectorToVec t)).adjoint (1 : ℝ)) :=
    adjoint_fderiv_comp_apply_one
      (f := fun W2 : Tensor ℝ [outDim, hidDim] => mlp l1 { l2 with weight := W2 } x)
      (g := fun y : Vec outDim => Tensor.mseLoss (vectorOfVec y) t)
      (hasFDerivAt_mlp_secondWeight l1 l2 x) (Tensor.hasFDerivAt_mseLoss t _)
  rw [hcomp, Tensor.adjoint_one_eq_mseLossBackward,
      matApplyLin_adjoint_apply, vectorOfVec_vectorToVec]

/-- The gradient of the loss with respect to the second-layer bias is `∂L/∂b2 = ∂L/∂y`, the output
gradient `vectorToVec (Tensor.mseLossBackward (vectorOfVec y) t)`. -/
theorem Vec.mlp_mseLoss_grad_secondBias :
    (fderiv ℝ (fun b2 : Vec outDim =>
        Tensor.mseLoss (vectorOfVec (mlp l1 { l2 with bias := vectorOfVec b2 } x)) t)
        (vectorToVec l2.bias)).adjoint (1 : ℝ)
      =
    vectorToVec (Tensor.mseLossBackward (vectorOfVec (mlp l1 l2 x)) t) := by
  let W1 := Tensor.matrixEquiv ℝ hidDim inDim l1.weight
  let A2 : Vec hidDim →L[ℝ] Vec outDim :=
    (Matrix.toEuclideanLin (Tensor.matrixEquiv ℝ outDim hidDim l2.weight)).toContinuousLinearMap
  have hf : HasFDerivAt (fun b2 : Vec outDim => mlp l1 { l2 with bias := vectorOfVec b2 } x)
      (ContinuousLinearMap.id ℝ (Vec outDim)) (vectorToVec l2.bias) := by
    have hfun : (fun b2 : Vec outDim => mlp l1 { l2 with bias := vectorOfVec b2 } x) =
        fun b2 : Vec outDim => A2 (relu (affine W1 (vectorToVec l1.bias) x)) + b2 := by
      funext b2
      change A2 (relu (affine W1 (vectorToVec l1.bias) x)) + vectorToVec (vectorOfVec b2) =
        A2 (relu (affine W1 (vectorToVec l1.bias) x)) + b2
      rw [vectorToVec_vectorOfVec]
    rw [hfun]
    exact (hasFDerivAt_id (vectorToVec l2.bias)).const_add _
  have hy : mlp l1 { l2 with bias := vectorOfVec (vectorToVec l2.bias) } x = mlp l1 l2 x :=
    congrArg (fun b => mlp l1 { l2 with bias := b } x) (vectorOfVec_vectorToVec l2.bias)
  have hcomp : (fderiv ℝ (fun b2 : Vec outDim =>
        Tensor.mseLoss (vectorOfVec (mlp l1 { l2 with bias := vectorOfVec b2 } x)) t)
        (vectorToVec l2.bias)).adjoint (1 : ℝ) =
      (ContinuousLinearMap.id ℝ (Vec outDim)).adjoint
        (((2 / (outDim : ℝ)) • innerSL ℝ
          (mlp l1 { l2 with bias := vectorOfVec (vectorToVec l2.bias) } x - vectorToVec t)).adjoint
            (1 : ℝ)) :=
    adjoint_fderiv_comp_apply_one
      (f := fun b2 : Vec outDim => mlp l1 { l2 with bias := vectorOfVec b2 } x)
      (g := fun y : Vec outDim => Tensor.mseLoss (vectorOfVec y) t) hf
      (Tensor.hasFDerivAt_mseLoss t _)
  rw [hcomp, Tensor.adjoint_one_eq_mseLossBackward, hy, ContinuousLinearMap.adjoint_id,
    ContinuousLinearMap.id_apply]

/-- When every coordinate of `z₁` is nonzero, the network output has Fréchet derivative
`∂y/∂b1 = W2 ∘ ReLU'(z₁)` with respect to the first-layer bias. -/
theorem Vec.hasFDerivAt_mlp_firstBias_of_ne_zero
    (hx : ∀ i : Fin hidDim,
      (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x) i ≠ 0) :
    HasFDerivAt (fun b1 : Vec hidDim => mlp { l1 with bias := vectorOfVec b1 } l2 x)
      ((Matrix.toEuclideanLin
          (Tensor.matrixEquiv ℝ outDim hidDim l2.weight)).toContinuousLinearMap.comp
        (reluDerivCLM
          (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x)))
      (vectorToVec l1.bias) := by
  let W1 := Tensor.matrixEquiv ℝ hidDim inDim l1.weight
  let W2 := Tensor.matrixEquiv ℝ outDim hidDim l2.weight
  let A1 : Vec inDim →L[ℝ] Vec hidDim := (Matrix.toEuclideanLin W1).toContinuousLinearMap
  have hfun : (fun b1 : Vec hidDim => mlp { l1 with bias := vectorOfVec b1 } l2 x) =
      affine W2 (vectorToVec l2.bias) ∘ relu ∘ fun b1 : Vec hidDim => A1 x + b1 := by
    funext b1
    change affine W2 (vectorToVec l2.bias) (relu (A1 x + vectorToVec (vectorOfVec b1))) =
      affine W2 (vectorToVec l2.bias) (relu (A1 x + b1))
    rw [vectorToVec_vectorOfVec]
  have hlin : HasFDerivAt (fun b1 : Vec hidDim => A1 x + b1)
      (ContinuousLinearMap.id ℝ (Vec hidDim)) (vectorToVec l1.bias) :=
    (hasFDerivAt_id (vectorToVec l1.bias)).const_add _
  have hrelu : HasFDerivAt relu (reluDerivCLM (affine W1 (vectorToVec l1.bias) x))
      (A1 x + vectorToVec l1.bias) :=
    hasFDerivAt_relu _ hx
  have hlin2 := hasFDerivAt_affine W2 (vectorToVec l2.bias) (relu (A1 x + vectorToVec l1.bias))
  have hcomp := HasFDerivAt.comp
    (f := relu ∘ fun b1 : Vec hidDim => A1 x + b1)
    (vectorToVec l1.bias) hlin2
    (HasFDerivAt.comp (f := fun b1 : Vec hidDim => A1 x + b1) (vectorToVec l1.bias) hrelu hlin)
  rw [ContinuousLinearMap.comp_id] at hcomp
  rw [hfun]
  exact hcomp

/-- When every coordinate of `z₁` is nonzero, the gradient of the loss with respect to the
first-layer bias is `ReLU'(z₁) (W2ᵀ (∂L/∂y))`. -/
theorem Vec.mlp_mseLoss_grad_firstBias_of_ne_zero
    (hx : ∀ i : Fin hidDim,
      (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x) i ≠ 0) :
    (fderiv ℝ (fun b1 : Vec hidDim =>
        Tensor.mseLoss (vectorOfVec (mlp { l1 with bias := vectorOfVec b1 } l2 x)) t)
        (vectorToVec l1.bias)).adjoint (1 : ℝ)
      =
    (reluDerivCLM (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x))
      ((Matrix.toEuclideanLin
          (Tensor.matrixEquiv ℝ outDim hidDim l2.weight)).toContinuousLinearMap.adjoint
        (vectorToVec (Tensor.mseLossBackward (vectorOfVec (mlp l1 l2 x)) t))) := by
  have hy : mlp { l1 with bias := vectorOfVec (vectorToVec l1.bias) } l2 x = mlp l1 l2 x :=
    congrArg (fun b => mlp { l1 with bias := b } l2 x) (vectorOfVec_vectorToVec l1.bias)
  have hcomp : (fderiv ℝ (fun b1 : Vec hidDim =>
        Tensor.mseLoss (vectorOfVec (mlp { l1 with bias := vectorOfVec b1 } l2 x)) t)
        (vectorToVec l1.bias)).adjoint (1 : ℝ) =
      ((Matrix.toEuclideanLin
          (Tensor.matrixEquiv ℝ outDim hidDim l2.weight)).toContinuousLinearMap.comp
        (reluDerivCLM
          (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x))).adjoint
        (((2 / (outDim : ℝ)) • innerSL ℝ
          (mlp { l1 with bias := vectorOfVec (vectorToVec l1.bias) } l2 x - vectorToVec t)).adjoint
            (1 : ℝ)) :=
    adjoint_fderiv_comp_apply_one
      (f := fun b1 : Vec hidDim => mlp { l1 with bias := vectorOfVec b1 } l2 x)
      (g := fun y : Vec outDim => Tensor.mseLoss (vectorOfVec y) t)
      (hasFDerivAt_mlp_firstBias_of_ne_zero l1 l2 x hx) (Tensor.hasFDerivAt_mseLoss t _)
  rw [hcomp, Tensor.adjoint_one_eq_mseLossBackward, hy, ContinuousLinearMap.adjoint_comp,
    ContinuousLinearMap.comp_apply, reluDerivCLM_adjoint_apply]

/-- When every coordinate of `z₁` is nonzero, the gradient of the loss with respect to the input
`x` is `W1ᵀ (ReLU'(z₁) (W2ᵀ (∂L/∂y)))`. -/
theorem Vec.mlp_mseLoss_grad_input_of_ne_zero
    (hx : ∀ i : Fin hidDim,
      (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x) i ≠ 0) :
    (fderiv ℝ (fun x : Vec inDim => Tensor.mseLoss (vectorOfVec (mlp l1 l2 x)) t)
        x).adjoint (1 : ℝ)
      =
    (Matrix.toEuclideanLin
        (Tensor.matrixEquiv ℝ hidDim inDim l1.weight)).toContinuousLinearMap.adjoint
      ((reluDerivCLM
          (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x))
        ((Matrix.toEuclideanLin
            (Tensor.matrixEquiv ℝ outDim hidDim l2.weight)).toContinuousLinearMap.adjoint
          (vectorToVec (Tensor.mseLossBackward (vectorOfVec (mlp l1 l2 x)) t)))) := by
  have hcomp :
      (fderiv ℝ (fun x : Vec inDim => Tensor.mseLoss (vectorOfVec (mlp l1 l2 x)) t)
        x).adjoint (1 : ℝ) =
      (mlpDerivCLM l1 l2 x).adjoint
        (((2 / (outDim : ℝ)) • innerSL ℝ (mlp l1 l2 x - vectorToVec t)).adjoint (1 : ℝ)) :=
    adjoint_fderiv_comp_apply_one (f := mlp l1 l2)
      (g := fun y : Vec outDim => Tensor.mseLoss (vectorOfVec y) t)
      (hasFDerivAt_mlp l1 l2 x hx) (Tensor.hasFDerivAt_mseLoss t _)
  rw [hcomp, Tensor.adjoint_one_eq_mseLossBackward]
  simp only [mlpDerivCLM, ContinuousLinearMap.adjoint_comp, ContinuousLinearMap.comp_apply,
    reluDerivCLM_adjoint_apply]

/-- When every coordinate of `z₁` is nonzero, the network output has Fréchet derivative
`dW1 ↦ W2 (ReLU'(z₁) (dW1 x))` with respect to the first-layer weights. -/
theorem Vec.hasFDerivAt_mlp_firstWeight_of_ne_zero
    (hx : ∀ i : Fin hidDim,
      (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x) i ≠ 0) :
    HasFDerivAt (fun W1 : Tensor ℝ [hidDim, inDim] => mlp { l1 with weight := W1 } l2 x)
      ((Matrix.toEuclideanLin
          (Tensor.matrixEquiv ℝ outDim hidDim l2.weight)).toContinuousLinearMap.comp
        ((reluDerivCLM
            (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x)).comp
          (matApplyLin (m := hidDim) (n := inDim) x))) l1.weight := by
  let L1 := matApplyLin (m := hidDim) (n := inDim) x
  let W2 := Tensor.matrixEquiv ℝ outDim hidDim l2.weight
  have hlin : HasFDerivAt (fun W1 : Tensor ℝ [hidDim, inDim] => L1 W1 + vectorToVec l1.bias)
      L1 l1.weight :=
    L1.hasFDerivAt.add_const (vectorToVec l1.bias)
  have hrelu : HasFDerivAt relu
      (reluDerivCLM (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x))
      (L1 l1.weight + vectorToVec l1.bias) :=
    hasFDerivAt_relu _ hx
  have hlin2 :=
    hasFDerivAt_affine W2 (vectorToVec l2.bias) (relu (L1 l1.weight + vectorToVec l1.bias))
  exact HasFDerivAt.comp
    (f := relu ∘ fun W1 : Tensor ℝ [hidDim, inDim] => L1 W1 + vectorToVec l1.bias)
    l1.weight hlin2
    (HasFDerivAt.comp (f := fun W1 : Tensor ℝ [hidDim, inDim] => L1 W1 + vectorToVec l1.bias)
      l1.weight hrelu hlin)

/-- When every coordinate of `z₁` is nonzero, the gradient of the loss with respect to
`l1.weight` is the outer product `Linear.batchBackwardWeight []` of the backpropagated hidden
gradient `ReLU'(z₁) (W2ᵀ (∂L/∂y))` and the input `x`. -/
theorem Vec.mlp_mseLoss_grad_firstWeight_of_ne_zero
    (hx : ∀ i : Fin hidDim,
      (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x) i ≠ 0) :
    (fderiv ℝ (fun W1 : Tensor ℝ [hidDim, inDim] =>
        Tensor.mseLoss (vectorOfVec (mlp { l1 with weight := W1 } l2 x)) t)
        l1.weight).adjoint (1 : ℝ)
      =
    Linear.batchBackwardWeight [] (vectorOfVec x)
      (vectorOfVec ((reluDerivCLM
          (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x))
        ((Matrix.toEuclideanLin
            (Tensor.matrixEquiv ℝ outDim hidDim l2.weight)).toContinuousLinearMap.adjoint
          (vectorToVec (Tensor.mseLossBackward (vectorOfVec (mlp l1 l2 x)) t))))) := by
  have hcomp : (fderiv ℝ (fun W1 : Tensor ℝ [hidDim, inDim] =>
        Tensor.mseLoss (vectorOfVec (mlp { l1 with weight := W1 } l2 x)) t)
        l1.weight).adjoint (1 : ℝ) =
      ((Matrix.toEuclideanLin
          (Tensor.matrixEquiv ℝ outDim hidDim l2.weight)).toContinuousLinearMap.comp
        ((reluDerivCLM
            (affine (Tensor.matrixEquiv ℝ hidDim inDim l1.weight) (vectorToVec l1.bias) x)).comp
          (matApplyLin (m := hidDim) (n := inDim) x))).adjoint
        (((2 / (outDim : ℝ)) • innerSL ℝ (mlp l1 l2 x - vectorToVec t)).adjoint (1 : ℝ)) :=
    adjoint_fderiv_comp_apply_one
      (f := fun W1 : Tensor ℝ [hidDim, inDim] => mlp { l1 with weight := W1 } l2 x)
      (g := fun y : Vec outDim => Tensor.mseLoss (vectorOfVec y) t)
      (hasFDerivAt_mlp_firstWeight_of_ne_zero l1 l2 x hx) (Tensor.hasFDerivAt_mseLoss t _)
  rw [hcomp, Tensor.adjoint_one_eq_mseLossBackward]
  simp only [ContinuousLinearMap.adjoint_comp, ContinuousLinearMap.comp_apply,
    reluDerivCLM_adjoint_apply, matApplyLin_adjoint_apply]

end

/-! ## The executable MLP -/

/-- `MLP.vjpOp` is the operation of the adjointness certificate `Tape.AdjointOp.mlp`: both compose
`VJPOp.linear l1`, `VJPOp.relu` and `VJPOp.linear l2`. -/
theorem MLP.vjpOp_eq_adjointOp {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim) (l2 : Linear ℝ hidDim outDim) :
    MLP.vjpOp l1 l2 = (Tape.AdjointOp.mlp l1 l2).op := rfl

/-- If no pre-activation coordinate of `W1 x + b1` is zero, the backward pass of `MLP.vjpOp` is
the adjoint of the derivative of `Vec.mlp` at `x`, the `fderiv` form of its input gradient. -/
theorem MLP.vjpOp_backward_eq_fderiv {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim) (l2 : Linear ℝ hidDim outDim) (x : Tensor ℝ [inDim])
    (hx : ∀ i : Fin hidDim, getScalar (Linear.forward l1 x) i ≠ 0) (δ : Tensor ℝ [outDim]) :
    vectorToVec ((MLP.vjpOp l1 l2).backward x δ) =
      (fderiv ℝ (Vec.mlp l1 l2) (vectorToVec x)).adjoint (vectorToVec δ) := by
  rw [MLP.vjpOp_eq_adjointOp]
  refine Tape.AdjointOp.mlp_backward_eq_fderiv l1 l2 x (fun i => ?_) δ
  simpa [← Linear.vectorToVec_forward, vectorToVec_ofLp] using hx i

end
end TorchLean
