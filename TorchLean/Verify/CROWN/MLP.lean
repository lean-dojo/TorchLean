/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN
public import TorchLean.Verify.CROWN.Activation.ReLU
public import TorchLean.Verify.CROWN.Op.ExecCROWN
public import TorchLean.NN.IR.Builder
public import TorchLean.NN.Models.MLP
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Verify.CROWN.BoundOps.Lawful
public import TorchLean.Verify.CROWN.FlatBox.Real

/-!
# Interval bounds of the two-layer MLP

The interval bound propagation `MLP.boundIBP l1 l2` of the library MLP `MLP.forward l1 l2`
(`TorchLean.NN.Models.MLP`), the model that `nn.mlp inDim outDim { hiddenWidths := [hidDim] }`
evaluates to, built from `IBP.linear` (`TorchLean.Verify.CROWN`) and `FlatBox.relu`.
`MLP.boundIBP_sound` proves over `ℝ` that `MLP.boundIBP l1 l2 xB` contains `MLP.forward l1 l2 x`
for every `x` in `xB`. The passes on graphs of registered operators and their soundness theorems,
including α-CROWN with and without ReLU phases, are in `TorchLean.CROWN.Op`.

`boundIBP` is the interval bound propagation of Gowal et al. (2018), Sec. 3, coded by hand.
Their Eq. (6) carries an affine layer in center-radius form, `μ' = W μ + b` and `r' = |W| r`.
`IBP.linear` uses the endpoint form, the smaller of `w * lo` and `w * hi` for each weight on the
lower side, which gives the same box over `ℝ` and lets each product round in one known direction.
The ReLU step is their Eq. (7), `[max lo 0, max hi 0]`, and both biases enter as point boxes.

Main declarations: `MLP.boundIBP`, `MLP.boundIBP_sound`.

References:
- CROWN: Zhang et al.,
  "Efficient Neural Network Robustness Certification with General Activation Functions",
  NeurIPS 2018, arXiv:1811.00866, Sec. 3.2 (the ReLU line of `ReLU.relaxUpperScalar_sound`).
- auto_LiRPA: Xu et al., "Automatic Perturbation Analysis for Scalable Certified Robustness and
  Beyond", NeurIPS 2020, arXiv:2002.12920.
- IBP: Gowal et al., "On the Effectiveness of Interval Bound Propagation for Training Verifiably
  Robust Models", 2018, arXiv:1810.12715, Sec. 3, Eqs. (6) and (7).
-/

@[expose] public section


namespace TorchLean.CROWN

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/--
Output box of `MLP.forward l1 l2` over the input box `xB` by interval propagation alone, with each
bias as a point box.

It is cheaper than the CROWN box of a graph output (`CROWN.Op.outputBoxCROWN?`) and usually looser.
Over `ℝ`, `MLP.boundIBP_sound` proves that it contains `MLP.forward l1 l2 x` for every `x` in `xB`.
-/
def MLP.boundIBP {inDim hidDim outDim : Nat} [BoundOps α]
  (l1 : Linear α inDim hidDim) (l2 : Linear α hidDim outDim)
  (xB : Box α (.dim inDim .scalar)) : Box α (.dim outDim .scalar) :=
  let z1B := IBP.linear l1.weight xB { lo := l1.bias, hi := l1.bias }
  let a1B : Box α (.dim hidDim .scalar) := (FlatBox.relu ⟨hidDim, z1B⟩).box
  IBP.linear l2.weight a1B { lo := l2.bias, hi := l2.bias }

/-!
Soundness of the interval bounds over `ℝ`, by monotonicity of ReLU and the interval matrix-vector
bound `IBP.linear_sound_real`.
-/

/-- `FlatBox.relu`, read as a vector box, encloses the ReLU of every point of the box over `ℝ`. -/
private theorem IBP.relu_sound_real {n : Nat}
  (zB : Box ℝ (.dim n .scalar))
  (z : Tensor ℝ [n])
  (hz : Box.Contains (α:=ℝ) zB z) :
  Box.Contains (α:=ℝ)
    ((FlatBox.relu ⟨n, zB⟩).box : Box ℝ (.dim n .scalar))
    (Tensor.relu (α:=ℝ) z) := by
  intro (i : Fin n)
  have hcoord := hz i
  change
    getScalar (FlatBox.relu ⟨n, zB⟩).box.lo i ≤
        getScalar (Tensor.relu (α := ℝ) z) i ∧
      getScalar (Tensor.relu (α := ℝ) z) i ≤
        getScalar (FlatBox.relu ⟨n, zB⟩).box.hi i
  simp only [FlatBox.relu, Tensor.relu, getScalar_map,
    Activation.relu_eq_max]
  exact ⟨max_le_max hcoord.1 (le_refl 0), max_le_max hcoord.2 (le_refl 0)⟩

/-- Over `ℝ`, `MLP.boundIBP l1 l2 xB` contains `MLP.forward l1 l2 x` for every `x` in `xB`. -/
theorem MLP.boundIBP_sound {inDim hidDim outDim : Nat}
  (l1 : Linear ℝ inDim hidDim) (l2 : Linear ℝ hidDim outDim)
  (xB : Box ℝ (.dim inDim .scalar))
  (x : Tensor ℝ [inDim])
  (hx : Box.Contains (α:=ℝ) xB x) :
  Box.Contains (α:=ℝ) (MLP.boundIBP (α:=ℝ) l1 l2 xB) (MLP.forward (α:=ℝ) l1 l2 x) := by
  -- Each bias box is the point box at the bias, which contains the bias.
  have point {n : Nat} (b : Tensor ℝ [n]) : Box.Contains (α:=ℝ) { lo := b, hi := b } b :=
    fun _ => ⟨le_rfl, le_rfl⟩
  exact IBP.linear_sound_real l2.weight _ _ _ l2.bias
    (IBP.relu_sound_real _ _
      (IBP.linear_sound_real l1.weight xB _ x l1.bias hx (point l1.bias)))
    (point l2.bias)

end TorchLean.CROWN
