/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.MLP
public import TorchLean.NN.Lipschitz.Network
public import TorchLean.Tensor.Contract

/-!
# MLP robustness: basic analytic lemmas

Spec-level linear layers and two-layer ReLU MLPs satisfy L2 Lipschitz bounds with the Frobenius
norm of each weight matrix as the layer constant. Distances and norms are Mathlib's `dist` and
`‖·‖` on real tensors, and for a weight matrix `W` the Frobenius norm is `‖W‖`.

## References

- PyTorch ReLU: https://pytorch.org/docs/stable/generated/torch.nn.functional.relu.html
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/-- Adding the same bias to two linear outputs does not change their L2 distance. -/
private theorem Linear.dist_eq_contract {inDim outDim : ℕ}
    (layer : Linear ℝ inDim outDim) (x y : Tensor ℝ [inDim]) :
    dist (forward layer x) (forward layer y) =
      dist (Tensor.contract layer.weight x _ _ [outDim] .matvec)
          (Tensor.contract layer.weight y _ _ [outDim] .matvec) := by
  unfold forward
  rw [dist_eq_norm, dist_eq_norm, add_sub_add_right_eq_sub]

/--
A linear layer is Lipschitz in L2 with the Frobenius norm of its weights as constant, an upper
bound on the spectral norm. The bias cancels in the difference of two outputs.
-/
theorem Linear.dist_forward_le {inDim outDim : ℕ}
    (layer : Linear ℝ inDim outDim) (x y : Tensor ℝ [inDim]) :
    dist (forward layer x) (forward layer y) ≤ ‖layer.weight‖ * dist x y := by
  rw [dist_eq_contract]
  exact Tensor.dist_contract_matvec_le layer.weight x y

/-- A two-layer ReLU MLP is Lipschitz in L2, with the product of the Frobenius norms of its two
weight matrices as constant.

The proof chains the two layer bounds through the $1$-Lipschitz ReLU. The product of layer norms
needs no information about the input region, which makes it cheap and usually looser than the
region-dependent CROWN bounds in `CROWN`. -/
theorem MLP.forward_dist_le {inDim hidDim outDim : ℕ}
    (l1 : Linear ℝ inDim hidDim)
    (l2 : Linear ℝ hidDim outDim) (x y : Tensor ℝ [inDim]) :
    dist (forward l1 l2 x) (forward l1 l2 y) ≤
      (‖l2.weight‖ * ‖l1.weight‖) * dist x y := by
  unfold forward
  exact Tensor.dist_comp_le (fun x => Tensor.relu (Linear.forward l1 x)) (Linear.forward l2)
    ‖l1.weight‖ ‖l2.weight‖
    (fun x y => (Tensor.dist_relu_le _ _).trans (Linear.dist_forward_le l1 x y))
    (Linear.dist_forward_le l2) (norm_nonneg _) x y

/--
A two-layer ReLU MLP is `Robustness.IsLipschitzContinuous` in L2, with the product of the
Frobenius norms of its two weight matrices as constant (`forward_dist_le`).

The statement matches the Lipschitz hypothesis of the certified-robustness lemmas in
`TorchLean.Verify.Robustness.LipschitzCertified`.
-/
theorem MLP.forward_lipschitz {inDim hidDim outDim : ℕ}
    (l1 : Linear ℝ inDim hidDim)
    (l2 : Linear ℝ hidDim outDim) :
    Robustness.IsLipschitzContinuous
      (f := fun x => forward l1 l2 x)
      (norm₁ := (‖·‖))
      (norm₂ := (‖·‖))
      (‖l2.weight‖ * ‖l1.weight‖) := by
  intro x y
  simpa [Robustness.distance, dist_eq_norm] using
    forward_dist_le l1 l2 x y

end TorchLean
