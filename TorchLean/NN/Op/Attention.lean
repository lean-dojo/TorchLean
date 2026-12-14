/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Softmax
public import TorchLean.Tensor.Op.Table.Attention
public import TorchLean.NN.Op.Matmul
public import TorchLean.NN.Attention.HardMask
public import TorchLean.NN.Attention.HardMask.FDeriv
public import TorchLean.NN.Tactic.OpDeriv
public import TorchLean.Tensor.AdjacentSwap.Adjoint
import Mathlib.Analysis.Calculus.Deriv.Prod

/-!
# Derivatives of the attention operators

We prove that the stored backward of masked softmax and of attention after its score product is
the adjoint of the Fréchet derivative of the real forward, at every constructor argument
(`Op.maskedSoftmax_backward_eq_adjoint`, `Op.attentionFromScores_prod_backward_eq_adjoint`). A
fiber of a hard-masked softmax is the smooth map `HardMask.weights`, which is zero on a
fiber without an allowed entry, so the certificates need no hypothesis.

The derivative of masked softmax is `fiberwiseCLM` of the row Jacobians
`HardMask.weightsDerivCLM`. The derivative of `Attention.weightedValues` after
`Attention.weights`, jointly in the scores, the value and the multiplier, is
`Attention.weightedValuesDerivCLM`, the tangent `Attention.weightedValuesJVP` transposed by
`Attention.weightedValuesBackward` (`Attention.dot_weightedValuesJVP`). Without leading axes, its
entry `(row, column)` along a curve of the scores, the values and the multipliers is
`Attention.hasDerivAt_weightedValues_get2`. With the `@[fun_prop]` rules
`HasPullbackAt.maskedSoftmax` and `HasPullbackAt.attentionWeightedValues`, `op_deriv` proves the
certificates. Attention without a multiplier is the same value product with the multiplier one
(`Attention.weightedValues_none_eq`) after the scaled score product and the key transpose
(`HasPullbackAt.batchTranspose`). Its certificate at every schedule is in
`TorchLean.Verify.RuntimeApprox.OnlineSoftmax.FDeriv`, since it needs the theorem that over the
reals the online schedule computes the two-pass forward.

For multi-head attention we prove the step of one head from these rules: by the two-pass schedule,
`Tensor.scaledDotProductAttention` without a multiplier has the stored
`Tensor.scaledDotProductAttentionBackward` as its pullback jointly in the query, the key and the
value, at every leading shape, scale and mask (`Attention.hasPullbackAt_scaledDotProductAttention`).
Stacked over the heads with `HasPullbackAt.stack`, its pullback is `Attention.headsBackward`
(`Attention.hasPullbackAt_heads`). The `@[fun_prop]` rules `HasPullbackAt.splitHeads`,
`HasPullbackAt.combineHeads`, `HasPullbackAt.project` and `HasPullbackAt.unstack` give the head
split, the head merge, the projections and the slices along the leading axis, and
`HasPullbackAt.attentionHeads` gives the attention of every head. With no leading axes, these rules
prove that the stored backward of multi-head attention is the adjoint of the derivative, jointly in
the four projections and the input (`Op.multiheadAttention_single_backward_eq_adjoint`).

With leading axes, the four projections are shared by the sequences. `HasPullbackAt.stackSlices`
gives the pullback of a map with a shared argument applied to every slice along a leading axis:
it adds the shared components and stacks the slice components. By induction on the leading
shape, `MultiheadAttention.batchBackward` with the parameter gradients added by
`MultiheadAttention.sum` is the pullback of `Tensor.mapLeading` of the forward
(`MultiheadAttention.hasPullbackAt_mapLeading`). With the `@[fun_prop]` rule
`HasPullbackAt.multiheadAttention` for this map, `op_deriv` proves the certificate at every leading
shape (`Op.multiheadAttention_backward_eq_adjoint`). The `op_deriv_simps` lemmas
`Tensor.maskedSoftmaxBackward_add` and `Tensor.maskedSoftmaxBackward_smul` state that the stored
masked softmax pullback is linear in the cotangent.
-/

@[expose] public section

open TorchLean.Shape TorchLean.Tensor
open scoped RealInnerProductSpace

namespace TorchLean

noncomputable section

/-- Over the reals, the masked vector pullback applies `HardMask.weightsDerivCLM` to the
upstream gradient, also on a vector without an allowed entry. -/
theorem Softmax.vectorToVec_innermostBackward_mask {n : Nat} (scores dY : Tensor ℝ [n])
    (mask : Tensor Bool [n]) : vectorToVec (innermostBackward scores dY (some mask)) =
      HardMask.weightsDerivCLM mask (vectorToVec scores) (vectorToVec dY) := by
  have h : innermostBackward scores dY (some mask) =
      backwardFromWeights (vec scores (some mask)) dY :=
    Tensor.ext_vector fun i => by
      rw [getScalar_innermostBackward, getScalar_backwardFromWeights]
  rw [h, HardMask.backward_eq_weightsDerivCLM]

namespace Op

variable {s : Shape} {n : Nat} {ι : Type}

/-- The fiber at `r` of a Boolean mask under the splitting `e`: entry `j` is the entry of the mask
at `e.symm (j, r)`. -/
def maskFiber (e : s.Coord ≃ Fin n × ι) (mask : Tensor Bool s) (r : ι) : Tensor Bool [n] :=
  Tensor.ofFn fun j => mask (e.symm (j, r))

end Op

namespace Tensor
open TorchLean.Op Tensor
variable {s : Shape} {n : Nat} {ι : Type}

/-- The derivative of masked softmax along `dim` at `x`: on the fiber at `r` it is the row
Jacobian `HardMask.weightsDerivCLM` of the mask fiber and the score fiber at `r`. -/
def maskedSoftmaxDerivCLM (x : Tensor ℝ s) (mask : Tensor Bool s) (dim : Fin s.rank) :
    Tensor ℝ s →L[ℝ] Tensor ℝ s :=
  Tensor.fiberwiseCLM (Coord.axisEquiv dim (shape := s)) fun r =>
    Softmax.HardMask.weightsDerivCLM (maskFiber (Coord.axisEquiv dim (shape := s)) mask r)
      (Tensor.fiberCLM (Coord.axisEquiv dim (shape := s)) r x)

/-- The entry of `Tensor.softmax y dim (some mask)` at `c` is the smooth masked weight
`HardMask.weights` of the mask fiber and the score fiber through `c`. -/
theorem softmax_mask_apply_weights (y : Tensor ℝ s) (dim : Fin s.rank) (mask : Tensor Bool s)
    (c : s.Coord) : (Tensor.softmax y dim (some mask)) c =
      Softmax.HardMask.weights
        (maskFiber (Coord.axisEquiv dim (shape := s)) mask (Coord.axisEquiv dim (shape := s) c).2)
        (Tensor.fiberCLM (Coord.axisEquiv dim (shape := s))
            (Coord.axisEquiv dim (shape := s) c).2 y)
        (Coord.axisEquiv dim (shape := s) c).1 := by
  rw [Tensor.softmax_apply, Option.map_some, ← vectorToVec_ofLp, Softmax.vectorToVec_vec_mask,
    Tensor.vectorToVec_fiber]
  rfl

/-- The entry of `Tensor.maskedSoftmaxBackward x mask δ dim` at `c` is the row Jacobian
`HardMask.weightsDerivCLM` at the fibers of the mask and `x` through `c`, applied to the
fiber of `δ` through `c`. -/
theorem maskedSoftmaxBackward_apply_weightsDerivCLM (x δ : Tensor ℝ s) (mask : Tensor Bool s)
    (dim : Fin s.rank) (c : s.Coord) : Tensor.maskedSoftmaxBackward x mask δ dim c =
      Softmax.HardMask.weightsDerivCLM
        (maskFiber (Coord.axisEquiv dim (shape := s)) mask (Coord.axisEquiv dim (shape := s) c).2)
        (Tensor.fiberCLM (Coord.axisEquiv dim (shape := s))
            (Coord.axisEquiv dim (shape := s) c).2 x)
        (Tensor.fiberCLM (Coord.axisEquiv dim (shape := s))
            (Coord.axisEquiv dim (shape := s) c).2 δ)
        (Coord.axisEquiv dim (shape := s) c).1 := by
  rw [Tensor.maskedSoftmaxBackward_apply, ← vectorToVec_ofLp,
    Softmax.vectorToVec_innermostBackward_mask, Tensor.vectorToVec_fiber,
    Tensor.vectorToVec_fiber]
  rfl

/-- Masked softmax along `dim` has derivative `maskedSoftmaxDerivCLM x mask dim` at every `x`, and
the stored backward `Tensor.maskedSoftmaxBackward` is its adjoint. -/
theorem hasPullbackAt_maskedSoftmax (dim : Fin s.rank) (mask : Tensor Bool s) (x : Tensor ℝ s) :
    HasPullbackAt (fun y => Tensor.softmax y dim (some mask))
    (Tensor.maskedSoftmaxDerivCLM x mask dim)
      (fun δ => Tensor.maskedSoftmaxBackward x mask δ dim) x :=
  HasPullbackAt.of_adjoint
    (hasFDerivAt_fiberwise _ _
      (fun r => Softmax.HardMask.weights (maskFiber (Coord.axisEquiv dim (shape := s)) mask r))
      _ x (fun y c => Tensor.softmax_mask_apply_weights y dim mask c)
      (fun _ => Softmax.HardMask.hasFDerivAt_weights _ _)) (fun δ => (fiberwiseCLM_adjoint _ _
      (fun r => Softmax.HardMask.weightsDerivCLM
          (maskFiber (Coord.axisEquiv dim (shape := s)) mask r)
        (Tensor.fiberCLM (Coord.axisEquiv dim (shape := s)) r x))
      (fun _ u w => Softmax.HardMask.inner_weightsDerivCLM _ _ u w) δ _
      (fun c => Tensor.maskedSoftmaxBackward_apply_weightsDerivCLM x δ mask dim c)).symm)

end Tensor

namespace HasPullbackAt

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {x : E} {s : Shape}
  {f : E → Tensor ℝ s} {Df : E →L[ℝ] Tensor ℝ s} {bf : Tensor ℝ s → E}

/-- Masked softmax along `dim` after `f`: the derivative is `maskedSoftmaxDerivCLM (f x) mask dim`
after `Df`, and the pullback applies the stored masked-softmax backward first. -/
@[fun_prop]
theorem maskedSoftmax (dim : Fin s.rank) (mask : Tensor Bool s) (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.softmax (f y) dim (some mask))
      ((Tensor.maskedSoftmaxDerivCLM (f x) mask dim).comp Df)
      (fun δ => bf (Tensor.maskedSoftmaxBackward (f x) mask δ dim)) x :=
  (Tensor.hasPullbackAt_maskedSoftmax dim mask (f x)).comp hf

end HasPullbackAt

namespace Op

variable {s : Shape}

/-- At every shape, axis and Boolean mask, masked softmax is differentiable in its scores and its
stored backward is the adjoint of the derivative. A fiber without an allowed entry is the constant
zero map. -/
@[op_cert TorchLean.Op.maskedSoftmax derivative]
theorem maskedSoftmax_backward_eq_adjoint (dim : Fin s.rank) (x : Tensor ℝ s)
    (mask : Tensor Bool s) (δ : Tensor ℝ s) :
    DifferentiableAt ℝ (fun y => (((Op.maskedSoftmax dim).rule? (α := ℝ) |>.get rfl).forward
        (y, mask, ())).1) x ∧
      (((Op.maskedSoftmax dim).rule? (α := ℝ) |>.get rfl).backward (x, mask, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.maskedSoftmax dim).rule? (α := ℝ) |>.get rfl).forward
          (y, mask, ())).1) x).adjoint δ := by
  op_deriv

end Op

namespace Tensor
variable {s : Shape}

/-- The stored masked softmax pullback maps a sum of cotangents to the sum of their pullbacks. -/
@[op_deriv_simps] theorem maskedSoftmaxBackward_add (x : Tensor ℝ s) (mask : Tensor Bool s)
    (dim : Fin s.rank) (δ δ' : Tensor ℝ s) : Tensor.maskedSoftmaxBackward x mask (δ + δ') dim =
      Tensor.maskedSoftmaxBackward x mask δ dim + Tensor.maskedSoftmaxBackward x mask δ' dim :=
  (linearOfTranspose _ _ (Tensor.hasPullbackAt_maskedSoftmax dim mask x).inner_eq).map_add δ δ'

/-- The stored masked softmax pullback commutes with multiplying the cotangent by `k`. -/
@[op_deriv_simps] theorem maskedSoftmaxBackward_smul (x : Tensor ℝ s) (mask : Tensor Bool s)
    (dim : Fin s.rank) (k : ℝ) (δ : Tensor ℝ s) : Tensor.maskedSoftmaxBackward x mask (k • δ) dim =
      k • Tensor.maskedSoftmaxBackward x mask δ dim :=
  (linearOfTranspose _ _ (Tensor.hasPullbackAt_maskedSoftmax dim mask x).inner_eq).map_smul k δ

end Tensor

namespace Attention

variable {batch : Shape} {rows keys width : Nat}

/-- The splitting of a coordinate of score matrices with the leading axes `batch` into its key and
the pair of its batch coordinate and its row. -/
def rowEquiv (batch : Shape) (rows keys : Nat) :
    (batch ++ [rows, keys]).Coord ≃ Fin keys × (batch.Coord × Fin rows) :=
  (Shape.Coord.appendEquiv batch [rows, keys]).trans
    { toFun := fun q => (q.2.2.1, (q.1, q.2.1))
      invFun := fun r => (r.2.1, (r.2.2, (r.1, PUnit.unit)))
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }

/-- Row `i` of the score matrix at the batch coordinate `b`, as a Euclidean vector, is the fiber at
`(b, i)` under `rowEquiv`. -/
theorem vectorToVec_unstack_batchSlice (S : Tensor ℝ (batch ++ [rows, keys])) (b : batch.Coord)
    (i : Fin rows) :
    vectorToVec ((S.batchSlice b).unstack i) =
    Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) S := by
  ext k
  rw [vectorToVec_ofLp, Tensor.fiberCLM_apply, ← get2_eq_getScalar_unstack, get2_eq_apply,
    batchSlice_apply]
  rfl

/-- Over the reals, the entry of the masked weights of the score matrix at `b` in row `i` and key
`k` is `HardMask.weights` of the mask row and the fiber of `S` at `(b, i)`. -/
theorem innermost_batchSlice_apply (S : Tensor ℝ (batch ++ [rows, keys]))
    (mask : Tensor Bool [rows, keys]) (b : batch.Coord) (i : Fin rows) (k : Fin keys) :
    Softmax.innermost (S.batchSlice b) (some mask) (i, k, PUnit.unit) =
      Softmax.HardMask.weights (mask.unstack i)
          (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) S)
        k := by
  rw [← get2_eq_apply, get2_eq_getScalar_unstack, Softmax.unstack_innermost_matrix, Option.map_some,
    ← vectorToVec_ofLp, Softmax.vectorToVec_vec_mask, vectorToVec_unstack_batchSlice]

/-- Over the reals, the entry of the centered softmax pullback of the masked weights of the
score matrix at `b`, in row `i` and key `k`, is `HardMask.weightsDerivCLM` of the mask row
at the fiber of `S` at `(b, i)`, applied to the fiber of `dS`. -/
theorem backwardFromWeights_batchSlice_apply (S dS : Tensor ℝ (batch ++ [rows, keys]))
    (mask : Tensor Bool [rows, keys]) (b : batch.Coord) (i : Fin rows) (k : Fin keys) :
    Softmax.backwardFromWeights (Softmax.innermost (S.batchSlice b) (some mask)) (dS.batchSlice b)
        (center := true) (i, k, PUnit.unit) =
      Softmax.HardMask.weightsDerivCLM (mask.unstack i)
        (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) S)
        (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) dS) k := by
  rw [← get2_eq_apply, get2_eq_getScalar_unstack,
    Softmax.unstack_backwardFromWeights (center := true), Softmax.unstack_innermost_matrix,
    Option.map_some, ← vectorToVec_ofLp,
    Softmax.HardMask.backward_eq_weightsDerivCLM (center := true),
    vectorToVec_unstack_batchSlice, vectorToVec_unstack_batchSlice]

/-- Over the reals, an entry of `values (weights S mask) V (some M)` is the sum over the keys of the
smooth hard-masked weight, the multiplier entry and the value entry. -/
theorem weightedValues_weights_some_apply (S M : Tensor ℝ (batch ++ [rows, keys]))
    (V : Tensor ℝ (batch ++ [keys, width])) (mask : Option (Tensor Bool [rows, keys]))
    (b : batch.Coord) (i : Fin rows) (d : Fin width) : weightedValues (weights S mask) V (some M)
        ((Shape.Coord.appendEquiv batch [rows, width]).symm (b, (i, d, PUnit.unit))) =
      ∑ k, Softmax.HardMask.weights ((mask.getD (Tensor.full [rows, keys] true)).unstack i)
          (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) S) k *
        M ((Shape.Coord.appendEquiv batch [rows, keys]).symm (b, (i, k, PUnit.unit))) *
        V ((Shape.Coord.appendEquiv batch [keys, width]).symm (b, (k, d, PUnit.unit))) := by
  rw [weightedValues_apply]
  simp only [Equiv.apply_symm_apply, Option.elim_some]
  rw [batchSlice_weights, Softmax.innermost_getD_allTrueMask (S.batchSlice b) mask,
    ← get2_eq_apply, get2_matmul_eq_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [get2_eq_apply, get2_eq_apply, Tensor.mul_apply, innermost_batchSlice_apply,
    batchSlice_apply, batchSlice_apply]

/-- Over the reals, an entry of `weightedValuesJVP (weights S mask) V M dS dV dM` is the sum over
the keys of the product rule for the weight, multiplier and value entries, with the weight tangent
`HardMask.weightsDerivCLM` at the score fiber. -/
theorem weightedValuesJVP_weights_apply (S M dS dM : Tensor ℝ (batch ++ [rows, keys]))
    (V dV : Tensor ℝ (batch ++ [keys, width])) (mask : Option (Tensor Bool [rows, keys]))
    (b : batch.Coord) (i : Fin rows) (d : Fin width) :
    weightedValuesJVP (weights S mask) V M dS dV dM
        ((Shape.Coord.appendEquiv batch [rows, width]).symm (b, (i, d, PUnit.unit))) =
      ∑ k, ((Softmax.HardMask.weightsDerivCLM
              ((mask.getD (Tensor.full [rows, keys] true)).unstack i)
              (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) S)
              (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) dS) k *
            M ((Shape.Coord.appendEquiv batch [rows, keys]).symm (b, (i, k, PUnit.unit))) +
          Softmax.HardMask.weights ((mask.getD (Tensor.full [rows, keys] true)).unstack i)
              (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) S) k *
            dM ((Shape.Coord.appendEquiv batch [rows, keys]).symm (b, (i, k, PUnit.unit)))) *
          V ((Shape.Coord.appendEquiv batch [keys, width]).symm (b, (k, d, PUnit.unit))) +
        Softmax.HardMask.weights ((mask.getD (Tensor.full [rows, keys] true)).unstack i)
            (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) S) k *
          M ((Shape.Coord.appendEquiv batch [rows, keys]).symm (b, (i, k, PUnit.unit))) *
          dV ((Shape.Coord.appendEquiv batch [keys, width]).symm (b, (k, d, PUnit.unit)))) := by
  rw [weightedValuesJVP_apply]
  simp only [Equiv.apply_symm_apply]
  rw [batchSlice_weights, Softmax.innermost_getD_allTrueMask (S.batchSlice b) mask]
  simp only [weightedValuesJVPSlice, Numeric.QuotientArithmetic.supported_real, Bool.not_false,
    Bool.false_eq_true, ↓reduceIte,
    scaledProductsSlice_two Numeric.QuotientArithmetic.supported_real, Tensor.scale_one]
  rw [← get2_eq_apply, get2_add, get2_matmul_eq_sum, get2_matmul_eq_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [get2_eq_apply, Tensor.mul_apply, Tensor.add_apply, batchSlice_apply]
  rw [innermost_batchSlice_apply, backwardFromWeights_batchSlice_apply]

/-- The value tangent `weightedValuesJVP` at the hard-masked weights of `S` is transposed by the
three components of `weightedValuesBackward`, packed as an L2 product. -/
theorem inner_weightedValuesJVP (S M : Tensor ℝ (batch ++ [rows, keys]))
    (V : Tensor ℝ (batch ++ [keys, width])) (mask : Option (Tensor Bool [rows, keys]))
    (u : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
      WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys]))))
    (δ : Tensor ℝ (batch ++ [rows, width])) :
    ⟪weightedValuesJVP (weights S mask) V M u.fst u.snd.fst u.snd.snd, δ⟫ =
      ⟪u, WithLp.toLp 2 ((weightedValuesBackward (weights S mask) V M δ).1,
        WithLp.toLp 2 ((weightedValuesBackward (weights S mask) V M δ).2.1,
          (weightedValuesBackward (weights S mask) V M δ).2.2))⟫ := by
  have h := dot_weightedValuesJVP S u.fst M u.snd.snd V u.snd.fst δ mask
  simp only [dot_eq_inner] at h
  rw [h, WithLp.prod_inner_apply, WithLp.prod_inner_apply]
  rfl

/-- The derivative of `values (weights S mask) V (some M)` jointly in the scores, the value and the
multiplier: the tangent `weightedValuesJVP` at the hard-masked weights of `S`. -/
def weightedValuesDerivCLM (S : Tensor ℝ (batch ++ [rows, keys]))
    (V : Tensor ℝ (batch ++ [keys, width]))
    (M : Tensor ℝ (batch ++ [rows, keys])) (mask : Option (Tensor Bool [rows, keys])) :
    WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
        WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys]))) →L[ℝ]
      Tensor ℝ (batch ++ [rows, width]) :=
  clmOfTranspose (fun u => weightedValuesJVP (weights S mask) V M u.fst u.snd.fst u.snd.snd)
    (fun δ => WithLp.toLp 2 ((weightedValuesBackward (weights S mask) V M δ).1,
      WithLp.toLp 2 ((weightedValuesBackward (weights S mask) V M δ).2.1,
        (weightedValuesBackward (weights S mask) V M δ).2.2)))
    (inner_weightedValuesJVP S M V mask)

/-- `weightedValuesDerivCLM S V M mask` applied to `u` is `weightedValuesJVP` along the three
components of `u`. -/
@[simp] theorem weightedValuesDerivCLM_apply (S : Tensor ℝ (batch ++ [rows, keys]))
    (V : Tensor ℝ (batch ++ [keys, width])) (M : Tensor ℝ (batch ++ [rows, keys]))
    (mask : Option (Tensor Bool [rows, keys]))
    (u : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
      WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys])))) :
    weightedValuesDerivCLM S V M mask u =
    weightedValuesJVP (weights S mask) V M u.fst u.snd.fst u.snd.snd :=
  rfl

/-- Over the reals, `values (weights S mask) V (some M)` has derivative
`weightedValuesDerivCLM S V M mask` jointly in the scores, the value and the multiplier, at every
point and for every mask. -/
theorem hasFDerivAt_weightedValues_weights (mask : Option (Tensor Bool [rows, keys]))
    (S M : Tensor ℝ (batch ++ [rows, keys])) (V : Tensor ℝ (batch ++ [keys, width])) :
    HasFDerivAt (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
        WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys]))) =>
        weightedValues (weights p.fst mask) p.snd.fst (some p.snd.snd))
      (weightedValuesDerivCLM S V M mask) (WithLp.toLp 2 (S, WithLp.toLp 2 (V, M))) := by
  have key (c : (batch ++ [rows, width]).Coord) :
      HasFDerivAt (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
          WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys]))) =>
          weightedValues (weights p.fst mask) p.snd.fst (some p.snd.snd) c)
        ((coordinateCLM c).comp (weightedValuesDerivCLM S V M mask))
        (WithLp.toLp 2 (S, WithLp.toLp 2 (V, M))) := by
    obtain ⟨⟨b, i, d, ⟨⟩⟩, rfl⟩ : ∃ q, (Shape.Coord.appendEquiv batch [rows, width]).symm q = c :=
      ⟨_, Equiv.symm_apply_apply _ _⟩
    have hw (k : Fin keys) := (EuclideanSpace.proj (𝕜 := ℝ) k).hasFDerivAt.comp
      (WithLp.toLp 2 (S, WithLp.toLp 2 (V, M)))
      ((Softmax.HardMask.hasFDerivAt_weights
          ((mask.getD (Tensor.full [rows, keys] true)).unstack i)
        (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) S)).comp
        (WithLp.toLp 2 (S, WithLp.toLp 2 (V, M)))
        ((Tensor.fiberCLM (rowEquiv batch rows keys) (b, i)).comp
          (WithLp.fstL 2 ℝ (Tensor ℝ (batch ++ [rows, keys]))
            (WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys]))))
          ).hasFDerivAt)
    have hm (k : Fin keys) :=
      ((coordinateCLM ((Shape.Coord.appendEquiv batch [rows, keys]).symm
        (b, (i, k, PUnit.unit)))).comp
        ((WithLp.sndL 2 ℝ (Tensor ℝ (batch ++ [keys, width]))
          (Tensor ℝ (batch ++ [rows, keys]))).comp
          (WithLp.sndL 2 ℝ (Tensor ℝ (batch ++ [rows, keys]))
            (WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys])))))
        ).hasFDerivAt (x := WithLp.toLp 2 (S, WithLp.toLp 2 (V, M)))
    have hv (k : Fin keys) :=
      ((coordinateCLM ((Shape.Coord.appendEquiv batch [keys, width]).symm
        (b, (k, d, PUnit.unit)))).comp
        ((WithLp.fstL 2 ℝ (Tensor ℝ (batch ++ [keys, width]))
          (Tensor ℝ (batch ++ [rows, keys]))).comp
          (WithLp.sndL 2 ℝ (Tensor ℝ (batch ++ [rows, keys]))
            (WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys])))))
        ).hasFDerivAt (x := WithLp.toLp 2 (S, WithLp.toLp 2 (V, M)))
    have hsum := HasFDerivAt.fun_sum (u := Finset.univ) fun k _ =>
      ((hw k).mul (hm k)).mul (hv k)
    have hfun : (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
          WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys]))) =>
          weightedValues (weights p.fst mask) p.snd.fst (some p.snd.snd)
            ((Shape.Coord.appendEquiv batch [rows, width]).symm (b, (i, d, PUnit.unit)))) =
        fun p => ∑ k, Softmax.HardMask.weights
          ((mask.getD (Tensor.full [rows, keys] true)).unstack i)
          (Tensor.fiberCLM (rowEquiv batch rows keys) (b, i) p.fst) k *
          p.snd.snd ((Shape.Coord.appendEquiv batch [rows, keys]).symm (b, (i, k, PUnit.unit))) *
          p.snd.fst ((Shape.Coord.appendEquiv batch [keys, width]).symm (b, (k, d, PUnit.unit))) :=
      funext fun p => weightedValues_weights_some_apply p.fst p.snd.snd p.snd.fst mask b i d
    rw [hfun]
    refine hsum.congr_fderiv (ContinuousLinearMap.ext fun u => ?_)
    rw [ContinuousLinearMap.comp_apply, coordinateCLM_apply, weightedValuesDerivCLM_apply,
      weightedValuesJVP_weights_apply, sum_apply]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [IsAddApply.add_apply, IsSMulApply.smul_apply,
        ContinuousLinearMap.comp_apply, smul_eq_mul,
      coordinateCLM_apply, WithLp.fstL_apply, WithLp.sndL_apply, EuclideanSpace.coe_proj,
      Function.comp_apply, Pi.mul_apply, WithLp.toLp_fst, WithLp.toLp_snd]
    ring
  convert Tensor.hasFDerivAt_of_coordinates _ _ _ key using 1
  exact ContinuousLinearMap.ext fun u => Tensor.ext fun c => by
    rw [assemble_apply]
    rfl

/-- Over the reals, `values (weights S mask) V (some M)` has the stored backward
`weightedValuesBackward` as the adjoint of its derivative, jointly in the scores, the value and the
multiplier. -/
theorem hasPullbackAt_weightedValues (mask : Option (Tensor Bool [rows, keys]))
    (S M : Tensor ℝ (batch ++ [rows, keys])) (V : Tensor ℝ (batch ++ [keys, width])) :
    HasPullbackAt (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
        WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys]))) =>
        weightedValues (weights p.fst mask) p.snd.fst (some p.snd.snd))
      (weightedValuesDerivCLM S V M mask)
          (fun δ => WithLp.toLp 2 ((weightedValuesBackward (weights S mask) V M δ).1,
        WithLp.toLp 2 ((weightedValuesBackward (weights S mask) V M δ).2.1,
          (weightedValuesBackward (weights S mask) V M δ).2.2)))
      (WithLp.toLp 2 (S, WithLp.toLp 2 (V, M))) :=
  ⟨hasFDerivAt_weightedValues_weights mask S M V, inner_weightedValuesJVP S M V mask⟩

/-- Each output coordinate of attention after its score product has derivative equal to the matching
coordinate of `Attention.weightedValuesJVP`.

Scores, values and multipliers may vary together along a real parameter, and the optional mask
stays fixed, including rows with no allowed key. This is entry `(row, column)` of the joint
derivative `hasFDerivAt_weightedValues_weights` without leading axes, along that curve.
-/
theorem hasDerivAt_weightedValues_get2
    (scores multiplier : ℝ → Tensor ℝ [rows, keys])
    (value : ℝ → Tensor ℝ [keys, width])
    (deltaScores deltaMultiplier : Tensor ℝ [rows, keys])
    (deltaValue : Tensor ℝ [keys, width])
    (mask : Option (Tensor Bool [rows, keys])) (point : ℝ)
    (hs : ∀ i : Fin rows, HasDerivAt (fun t => vectorToVec ((scores t).unstack i))
      (vectorToVec (deltaScores.unstack i)) point)
    (hm : ∀ (i : Fin rows) (k : Fin keys), HasDerivAt (fun t => get2 (multiplier t) i k)
      (get2 deltaMultiplier i k) point)
    (hv : ∀ (k : Fin keys) (j : Fin width), HasDerivAt (fun t => get2 (value t) k j)
      (get2 deltaValue k j) point) (row : Fin rows) (column : Fin width) :
    HasDerivAt
      (fun t => get2 (weightedValues (batch := .scalar)
        (Attention.weights (batch := .scalar) (scores t) mask) (value t)
        (some (multiplier t)))
        row column)
      (get2 (weightedValuesJVP (batch := .scalar)
        (Attention.weights (batch := .scalar) (scores point) mask) (value point)
        (multiplier point) deltaScores deltaValue deltaMultiplier) row column) point := by
  have hcoord {m n : Nat} (f : ℝ → Tensor ℝ [m, n]) (f' : Tensor ℝ [m, n])
      (h : ∀ i k, HasDerivAt (fun t => get2 (f t) i k) (get2 f' i k) point) :
      HasDerivAt f f' point := by
    have hpi : HasDerivAt (fun t => coordinateEquiv [m, n] (f t)) (coordinateEquiv [m, n] f')
        point := hasDerivAt_pi.2 fun ⟨i, k, ⟨⟩⟩ => by
      show HasDerivAt (fun t => f t (i, k, PUnit.unit)) (f' (i, k, PUnit.unit)) point
      simpa only [get2_eq_apply] using h i k
    simpa only [Function.comp_def, ContinuousLinearEquiv.coe_coe,
      ContinuousLinearEquiv.symm_apply_apply] using
      (coordinateEquiv [m, n]).symm.hasFDerivAt.comp_hasDerivAt point hpi
  have hS := hcoord scores deltaScores fun i k => by
    simpa only [Function.comp_def, EuclideanSpace.coe_proj, vectorToVec_ofLp,
      ← get2_eq_getScalar_unstack] using
      (EuclideanSpace.proj (𝕜 := ℝ) k).hasFDerivAt.comp_hasDerivAt point (hs i)
  have hγ : HasDerivAt (fun t => WithLp.toLp 2 (scores t, WithLp.toLp 2 (value t, multiplier t)))
      (WithLp.toLp 2 (deltaScores, WithLp.toLp 2 (deltaValue, deltaMultiplier))) point :=
    (WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.hasFDerivAt.comp_hasDerivAt point
      (hS.prodMk ((WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.hasFDerivAt.comp_hasDerivAt
        point ((hcoord value deltaValue hv).prodMk (hcoord multiplier deltaMultiplier hm))))
  simp only [get2_eq_apply]
  exact (coordinateCLM ((row, column, PUnit.unit) : Shape.Coord [rows, width])).hasFDerivAt
    |>.comp_hasDerivAt point ((hasFDerivAt_weightedValues_weights (batch := .scalar) mask
      (scores point) (multiplier point) (value point)).comp_hasDerivAt point hγ)

end Attention

namespace HasPullbackAt

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {x : E}
  {batch : Shape} {rows keys width : Nat}
  {f : E → Tensor ℝ (batch ++ [rows, keys])} {g : E → Tensor ℝ (batch ++ [keys, width])}
  {h : E → Tensor ℝ (batch ++ [rows, keys])}
  {Df : E →L[ℝ] Tensor ℝ (batch ++ [rows, keys])} {Dg : E →L[ℝ] Tensor ℝ (batch ++ [keys, width])}
  {Dh : E →L[ℝ] Tensor ℝ (batch ++ [rows, keys])}
  {bf : Tensor ℝ (batch ++ [rows, keys]) → E} {bg : Tensor ℝ (batch ++ [keys, width]) → E}
  {bh : Tensor ℝ (batch ++ [rows, keys]) → E}

/-- Attention after its score product applied to three maps: the derivative is
`weightedValuesDerivCLM` after the derivatives of the scores, the value and the multiplier, and the
pullback applies the three components of `weightedValuesBackward`. -/
@[fun_prop]
theorem attentionWeightedValues (mask : Option (Tensor Bool [rows, keys]))
    (hf : HasPullbackAt f Df bf x) (hg : HasPullbackAt g Dg bg x) (hh : HasPullbackAt h Dh bh x) :
    HasPullbackAt (fun y =>
    Attention.weightedValues (Attention.weights (f y) mask) (g y) (some (h y)))
      ((Attention.weightedValuesDerivCLM (f x) (g x) (h x) mask).comp
        ((WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.toContinuousLinearMap.comp
          (Df.prod ((WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.toContinuousLinearMap.comp
            (Dg.prod Dh)))))
      (fun δ =>
          bf (Attention.weightedValuesBackward (Attention.weights (f x) mask) (g x) (h x) δ).1 +
        (bg (Attention.weightedValuesBackward (Attention.weights (f x) mask) (g x) (h x) δ).2.1 +
          bh (Attention.weightedValuesBackward (Attention.weights (f x) mask) (g x) (h x) δ).2.2))
              x :=
  HasPullbackAt.comp (f := fun y => WithLp.toLp 2 (f y, WithLp.toLp 2 (g y, h y)))
    (Attention.hasPullbackAt_weightedValues mask (f x) (h x) (g x)) (hf.toLp_prod (hg.toLp_prod hh))

end HasPullbackAt

namespace Op

/-- At every leading shape, mask (`masked` and its value `ms` at the Boolean port) and matrix
sizes, attention after its score product is
differentiable jointly in the scores, the value and the multiplier, and its stored backward is the
adjoint of the derivative. A row without an allowed key has constant zero weights. -/
@[op_cert TorchLean.Op.attentionFromScores derivative 0 1 2]
theorem attentionFromScores_prod_backward_eq_adjoint {batch : Shape} {rows keys width : Nat}
    (masking : Op.Masking) (ms : Port.Values ℝ (Op.maskPorts masking [rows, keys]))
    (s : Tensor ℝ (batch ++ [rows, keys]))
    (v : Tensor ℝ (batch ++ [keys, width])) (m : Tensor ℝ (batch ++ [rows, keys]))
    (δ : Tensor ℝ (batch ++ [rows, width])) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
          WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys]))) =>
        (((Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
            (width := width) masking).rule? (α := ℝ)
          |>.get rfl).forward (p.fst, p.snd.fst, p.snd.snd, ms)).1)
      (WithLp.toLp 2 (s, WithLp.toLp 2 (v, m))) ∧
    WithLp.toLp 2
        ((((Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
            (width := width) masking).rule? (α := ℝ)
          |>.get rfl).backward (s, v, m, ms) (δ, ())).1,
        WithLp.toLp 2
          ((((Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
              (width := width) masking).rule? (α := ℝ)
            |>.get rfl).backward (s, v, m, ms) (δ, ())).2.1,
          (((Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
              (width := width) masking).rule? (α := ℝ)
            |>.get rfl).backward (s, v, m, ms) (δ, ())).2.2.1)) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
          WithLp 2 (Tensor ℝ (batch ++ [keys, width]) × Tensor ℝ (batch ++ [rows, keys]))) =>
        (((Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
            (width := width) masking).rule? (α := ℝ)
          |>.get rfl).forward (p.fst, p.snd.fst, p.snd.snd, ms)).1)
        (WithLp.toLp 2 (s, WithLp.toLp 2 (v, m)))).adjoint δ := by
  op_deriv

end Op

namespace HasPullbackAt

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {x : E} {batch : Shape}
  {m n : Nat} {f : E → Tensor ℝ (batch ++ [m, n])} {Df : E →L[ℝ] Tensor ℝ (batch ++ [m, n])}
  {bf : Tensor ℝ (batch ++ [m, n]) → E}

/-- The transpose of the trailing matrix axes after `f`: the derivative is `permuteCLM` after
`Df`, and the pullback transposes the cotangent back before `bf`. -/
@[fun_prop]
theorem batchTranspose (hout : batch ++ [n, m] =
      (batch ++ [m, n]).permute (Shape.adjacentSwap (batch ++ [m, n]) batch.rank))
    (hf : HasPullbackAt f Df bf x) : HasPullbackAt
      (fun y => Tensor.permute (f y) (Shape.adjacentSwap (batch ++ [m, n]) batch.rank)
        (batch ++ [n, m]) hout)
      ((Tensor.permuteCLM (Shape.adjacentSwap (batch ++ [m, n]) batch.rank) (batch ++ [n, m])
        hout).comp Df)
      (fun δ => bf (Tensor.permute δ (Shape.adjacentSwap (batch ++ [n, m]) batch.rank)
        (batch ++ [m, n]))) x := by
  simpa only [Tensor.permuteCLM_apply] using
    clm (Tensor.permuteCLM (Shape.adjacentSwap (batch ++ [m, n]) batch.rank) (batch ++ [n, m])
        hout)
      (fun δ => Tensor.permute δ (Shape.adjacentSwap (batch ++ [n, m]) batch.rank)
        (batch ++ [m, n]))
      (fun u δ => by
        rw [Tensor.permuteCLM_apply, ← dot_eq_inner, ← dot_eq_inner,
          dot_permute_batch_transpose])
      hf

end HasPullbackAt

namespace Attention

variable {batch : Shape} {rows keys width : Nat}

/-- Over the reals, the value product without a multiplier is the value product with the
multiplier one. -/
theorem weightedValues_none_eq (W : Tensor ℝ (batch ++ [rows, keys]))
    (V : Tensor ℝ (batch ++ [keys, width])) :
    weightedValues W V none = weightedValues W V (some (Tensor.full _ 1)) := by
  have h (b : batch.Coord) :
      W.batchSlice b * (Tensor.full (batch ++ [rows, keys]) (1 : ℝ)).batchSlice b =
        W.batchSlice b :=
    Tensor.ext fun q => by
      rw [Tensor.mul_apply, batchSlice_apply, batchSlice_apply, Tensor.full_apply, mul_one]
  refine Tensor.ext fun c => ?_
  simp only [weightedValues_apply, Option.elim_none, Option.elim_some, h]

/-- Over the reals, attention after its score product without a multiplier is differentiable
jointly in the scores and the value at every leading shape and mask, and the score and value
cotangents of `Attention.weightedValuesBackward` at the multiplier one are its pullback: the value
product with the multiplier one (`weightedValues_none_eq`) and
`HasPullbackAt.attentionWeightedValues` at a constant multiplier. -/
theorem hasPullbackAt_attentionFromScores (mask : Option (Tensor Bool [rows, keys]))
    (S : Tensor ℝ (batch ++ [rows, keys])) (V : Tensor ℝ (batch ++ [keys, width])) :
    HasPullbackAt (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
        Tensor ℝ (batch ++ [keys, width])) => weightedValues (weights p.fst mask) p.snd none)
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
          Tensor ℝ (batch ++ [keys, width])) => weightedValues (weights p.fst mask) p.snd none)
        (WithLp.toLp 2 (S, V)))
      (fun δ => WithLp.toLp 2
        ((weightedValuesBackward (weights S mask) V (Tensor.full _ 1) δ).1,
          (weightedValuesBackward (weights S mask) V (Tensor.full _ 1) δ).2.1))
      (WithLp.toLp 2 (S, V)) := by
  have hid := hasPullbackAt_id (WithLp.toLp 2 (S, V))
  have h := HasPullbackAt.attentionWeightedValues mask hid.fst hid.snd
    (hasPullbackAt_const (Tensor.full (batch ++ [rows, keys]) (1 : ℝ)) _)
  have hf : (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
        Tensor ℝ (batch ++ [keys, width])) => weightedValues (weights p.fst mask) p.snd none) =
      fun p => weightedValues (weights p.fst mask) p.snd (some (Tensor.full _ 1)) :=
    funext fun _ => weightedValues_none_eq _ _
  rw [hf]
  refine h.congr_deriv h.hasFDerivAt.fderiv.symm fun δ => ?_
  simp only [← WithLp.toLp_add, Prod.mk_add_mk, add_zero, zero_add]
  rfl

/-- Over the reals, scaled dot-product attention without a multiplier is differentiable jointly in
the query, the key and the value at every leading shape, scale and mask, and the stored
`Tensor.scaledDotProductAttentionBackward` is its pullback. -/
theorem hasPullbackAt_scaledDotProductAttention {depth : Nat} (scale : ℝ)
    (mask : Option (Tensor Bool [rows, keys])) (Q : Tensor ℝ (batch ++ [rows, depth]))
    (K : Tensor ℝ (batch ++ [keys, depth])) (V : Tensor ℝ (batch ++ [keys, width])) :
    HasPullbackAt (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, depth]) ×
        WithLp 2 (Tensor ℝ (batch ++ [keys, depth]) × Tensor ℝ (batch ++ [keys, width]))) =>
        Tensor.scaledDotProductAttention p.fst p.snd.fst p.snd.snd scale mask)
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, depth]) ×
          WithLp 2 (Tensor ℝ (batch ++ [keys, depth]) × Tensor ℝ (batch ++ [keys, width]))) =>
          Tensor.scaledDotProductAttention p.fst p.snd.fst p.snd.snd scale mask)
        (WithLp.toLp 2 (Q, WithLp.toLp 2 (K, V))))
      (fun δ => WithLp.toLp 2
        ((Tensor.scaledDotProductAttentionBackward Q K V scale mask none δ).1,
        WithLp.toLp 2 ((Tensor.scaledDotProductAttentionBackward Q K V scale mask none δ).2.1,
          (Tensor.scaledDotProductAttentionBackward Q K V scale mask none δ).2.2.1)))
      (WithLp.toLp 2 (Q, WithLp.toLp 2 (K, V))) := by
  have hid := hasPullbackAt_id (WithLp.toLp 2 (Q, WithLp.toLp 2 (K, V)))
  have h := HasPullbackAt.attentionWeightedValues mask
    (HasPullbackAt.scaledMatmul (Shape.CanBroadcastTo.refl batch)
      (Shape.CanBroadcastTo.refl batch) scale hid.fst
      (HasPullbackAt.batchTranspose (by tensor_shape) hid.snd.fst))
    hid.snd.snd (hasPullbackAt_const (Tensor.full (batch ++ [rows, keys]) (1 : ℝ)) _)
  have hf : (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, depth]) ×
        WithLp 2 (Tensor ℝ (batch ++ [keys, depth]) × Tensor ℝ (batch ++ [keys, width]))) =>
        Tensor.scaledDotProductAttention p.fst p.snd.fst p.snd.snd scale mask) =
      fun p => weightedValues (weights (scaledMatmul (Shape.CanBroadcastTo.refl batch)
        (Shape.CanBroadcastTo.refl batch) p.fst (Tensor.permute p.snd.fst
          (Shape.adjacentSwap (batch ++ [keys, depth]) batch.rank) (batch ++ [depth, keys]))
        scale) mask) p.snd.snd (some (Tensor.full _ 1)) :=
    funext fun _ => weightedValues_none_eq _ _
  rw [hf]
  refine h.congr_deriv h.hasFDerivAt.fderiv.symm fun δ => ?_
  simp only [← WithLp.toLp_add, Prod.mk_add_mk, add_zero, zero_add]
  rfl

end Attention

namespace Tensor

/-- Exchanging the two leading axes is transposed by exchanging them back. -/
theorem inner_permute_adjacentSwap_zero {m n : Nat} {t : Shape} (x : Tensor ℝ (m :: n :: t))
    (z : Tensor ℝ (n :: m :: t))
    (hout : n :: m :: t = Shape.permute (m :: n :: t) (Shape.adjacentSwap (m :: n :: t) 0))
    (hout' : m :: n :: t = Shape.permute (n :: m :: t) (Shape.adjacentSwap (n :: m :: t) 0)) :
    ⟪Tensor.permute x (Shape.adjacentSwap (m :: n :: t) 0) (n :: m :: t) hout, z⟫ =
      ⟪x, Tensor.permute z (Shape.adjacentSwap (n :: m :: t) 0) (m :: n :: t) hout'⟫ := by
  rw [Tensor.inner_eq_sum, Tensor.inner_eq_sum]
  simp only [permute_adjacentSwap_zero_apply]
  exact Fintype.sum_equiv
    ({ toFun := fun c => (c.2.1, c.1, c.2.2), invFun := fun c => (c.2.1, c.1, c.2.2),
       left_inv := fun _ => rfl, right_inv := fun _ => rfl } :
      Shape.Coord (n :: m :: t) ≃ Shape.Coord (m :: n :: t)) _ _ fun _ => rfl

/-- The slice `i` along the leading axis, as a continuous linear map. -/
def unstackCLM {k : Nat} {s : Shape} (i : Fin k) : Tensor ℝ (k :: s) →L[ℝ] Tensor ℝ s :=
  LinearMap.toContinuousLinearMap
    { toFun := fun x => x.unstack i
      map_add' := fun x y => Tensor.ext fun c => by
        simp only [Tensor.unstack_apply, Tensor.add_apply]
      map_smul' := fun a x => Tensor.ext fun c => by
        simp only [Tensor.unstack_apply, Tensor.smul_apply, RingHom.id_apply] }

/-- `unstackCLM i` applied to `x` is the slice `x.unstack i`. -/
@[simp] theorem unstackCLM_apply {k : Nat} {s : Shape} (i : Fin k) (x : Tensor ℝ (k :: s)) :
    unstackCLM i x = x.unstack i :=
  rfl

/-- The slice `i` along the leading axis is transposed by the stack with `δ` at `i` and zero at
every other index. -/
theorem inner_unstack {k : Nat} {s : Shape} (i : Fin k) (x : Tensor ℝ (k :: s))
    (δ : Tensor ℝ s) :
    ⟪x.unstack i, δ⟫ = ⟪x, Tensor.stackLeading fun j => if j = i then δ else 0⟫ := by
  rw [inner_eq_sum_unstack x, Finset.sum_eq_single i, unstack_stackLeading, ite_eq_left rfl]
  · intro j _ hj
    rw [unstack_stackLeading, ite_eq_right hj, inner_zero_right]
  · intro hi
    exact absurd (Finset.mem_univ i) hi

/-- Without batch axes, the batched matrix product is `Tensor.matmul`. -/
theorem batchMatmul_refl_scalar {m n p : Nat} (A : Tensor ℝ [m, n]) (B : Tensor ℝ [n, p]) :
    batchMatmul (Shape.CanBroadcastTo.refl .scalar) (Shape.CanBroadcastTo.refl .scalar) A B =
      matmul A B := by
  simp only [batchMatmul, broadcast_self, matmulCommonBatch_scalar]

/-- The stack of `m` tensors of shape `s` along a leading axis, as a continuous linear map. -/
def stackCLM (m : Nat) (s : Shape) : (Fin m → Tensor ℝ s) →L[ℝ] Tensor ℝ (m :: s) :=
  LinearMap.toContinuousLinearMap
    { toFun := fun G => Tensor.stackLeading G
      map_add' := fun G H => Tensor.ext fun c => by
        simp only [Tensor.stackLeading_apply, Pi.add_apply, Tensor.add_apply]
      map_smul' := fun a G => Tensor.ext fun c => by
        simp only [Tensor.stackLeading_apply, Pi.smul_apply, Tensor.smul_apply,
          RingHom.id_apply] }

/-- `stackCLM m s` applied to `G` is the stack `Tensor.stackLeading G`. -/
@[simp] theorem stackCLM_apply (m : Nat) (s : Shape) (G : Fin m → Tensor ℝ s) :
    stackCLM m s G = Tensor.stackLeading G :=
  rfl

/-- Adding over `i` the stacks with `G i` at the index `i` and zero at every other index gives the
stack of `G`. -/
theorem sum_stackLeading_ite {m : Nat} {s : Shape} (G : Fin m → Tensor ℝ s) :
    (∑ i, Tensor.stackLeading fun j => if j = i then G i else 0) = Tensor.stackLeading G := by
  rw [← stackLeading_unstack (∑ i, Tensor.stackLeading fun j => if j = i then G i else 0)]
  congr 1
  funext j
  rw [← unstackCLM_apply, map_sum]
  simp only [unstackCLM_apply, unstack_stackLeading, Fintype.sum_ite_eq]

end Tensor

namespace MultiheadAttention

variable {n numHeads headDim : Nat}

/-- Splitting the features into heads is transposed by combining the heads. -/
theorem inner_splitHeads (x : Tensor ℝ [n, numHeads * headDim])
    (H : Tensor ℝ [numHeads, n, headDim]) :
    ⟪splitHeads x numHeads headDim rfl, H⟫ = ⟪x, combineHeads H⟫ :=
  (Tensor.inner_permute_adjacentSwap_zero _ H _ (by tensor_shape)).trans
    (Tensor.inner_reshape _ _ _)

/-- Splitting the features of `n` rows into `numHeads` heads of width `headDim`, as a continuous
linear map. -/
def splitHeadsCLM (n numHeads headDim : Nat) :
    Tensor ℝ [n, numHeads * headDim] →L[ℝ] Tensor ℝ [numHeads, n, headDim] :=
  clmOfTranspose (fun x => splitHeads x numHeads headDim rfl) (fun H => combineHeads H)
    inner_splitHeads

/-- `splitHeadsCLM n numHeads headDim` applied to `x` is `splitHeads x numHeads headDim rfl`. -/
@[simp] theorem splitHeadsCLM_apply (x : Tensor ℝ [n, numHeads * headDim]) :
    splitHeadsCLM n numHeads headDim x = splitHeads x numHeads headDim rfl :=
  rfl

/-- Combining the heads is transposed by splitting the features into heads. -/
theorem inner_combineHeads (H : Tensor ℝ [numHeads, n, headDim])
    (x : Tensor ℝ [n, numHeads * headDim]) :
    ⟪combineHeads H, x⟫ = ⟪H, splitHeads x numHeads headDim rfl⟫ := by
  rw [real_inner_comm, ← inner_splitHeads, real_inner_comm]

/-- Combining `numHeads` heads of width `headDim` over `n` rows, as a continuous linear map. -/
def combineHeadsCLM (n numHeads headDim : Nat) :
    Tensor ℝ [numHeads, n, headDim] →L[ℝ] Tensor ℝ [n, numHeads * headDim] :=
  clmOfTranspose (fun H => combineHeads H) (fun x => splitHeads x numHeads headDim rfl)
    inner_combineHeads

/-- `combineHeadsCLM n numHeads headDim` applied to `H` is `combineHeads H`. -/
@[simp] theorem combineHeadsCLM_apply (H : Tensor ℝ [numHeads, n, headDim]) :
    combineHeadsCLM n numHeads headDim H = combineHeads H :=
  rfl

end MultiheadAttention

namespace HasPullbackAt

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {x : E}

/-- Splitting the features of a map into heads: the derivative is `splitHeadsCLM` after `Df`, and
the pullback combines the heads first. -/
@[fun_prop]
theorem splitHeads {n numHeads headDim : Nat} {f : E → Tensor ℝ [n, numHeads * headDim]}
    {Df : E →L[ℝ] Tensor ℝ [n, numHeads * headDim]} {bf : Tensor ℝ [n, numHeads * headDim] → E}
    (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => MultiheadAttention.splitHeads (f y) numHeads headDim rfl)
      ((MultiheadAttention.splitHeadsCLM n numHeads headDim).comp Df)
      (fun δ => bf (MultiheadAttention.combineHeads δ)) x := by
  simpa only [MultiheadAttention.splitHeadsCLM_apply] using
    clm (MultiheadAttention.splitHeadsCLM n numHeads headDim)
      (fun H => MultiheadAttention.combineHeads H) MultiheadAttention.inner_splitHeads hf

/-- Combining the heads of a map: the derivative is `combineHeadsCLM` after `Df`, and the pullback
splits the features into heads first. -/
@[fun_prop]
theorem combineHeads {n numHeads headDim : Nat} {f : E → Tensor ℝ [numHeads, n, headDim]}
    {Df : E →L[ℝ] Tensor ℝ [numHeads, n, headDim]} {bf : Tensor ℝ [numHeads, n, headDim] → E}
    (hf : HasPullbackAt f Df bf x) : HasPullbackAt (fun y => MultiheadAttention.combineHeads (f y))
      ((MultiheadAttention.combineHeadsCLM n numHeads headDim).comp Df)
      (fun δ => bf (MultiheadAttention.splitHeads δ numHeads headDim rfl)) x := by
  simpa only [MultiheadAttention.combineHeadsCLM_apply] using
    clm (MultiheadAttention.combineHeadsCLM n numHeads headDim)
      (fun x => MultiheadAttention.splitHeads x numHeads headDim rfl)
      MultiheadAttention.inner_combineHeads hf

/-- The matrix product of two maps, by the product rule, pulled back by the two components of
`batchMatmulBackward` at the operands `f x` and `g x`. -/
@[fun_prop]
theorem matmul {m k p : Nat} {f : E → Tensor ℝ [m, k]} {g : E → Tensor ℝ [k, p]}
    {Df : E →L[ℝ] Tensor ℝ [m, k]} {Dg : E →L[ℝ] Tensor ℝ [k, p]} {bf : Tensor ℝ [m, k] → E}
    {bg : Tensor ℝ [k, p] → E} (hf : HasPullbackAt f Df bf x) (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => Tensor.matmul (f y) (g y))
      (((Tensor.batchMatmulCLM (Shape.CanBroadcastTo.refl .scalar)
          (Shape.CanBroadcastTo.refl .scalar)).flip (g x)).comp Df +
        (Tensor.batchMatmulCLM (Shape.CanBroadcastTo.refl .scalar)
          (Shape.CanBroadcastTo.refl .scalar) (f x)).comp Dg)
      (fun δ => bf (Tensor.batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar)
          (Shape.CanBroadcastTo.refl .scalar) (f x) (g x) δ).1 +
        bg (Tensor.batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar)
          (Shape.CanBroadcastTo.refl .scalar) (f x) (g x) δ).2) x := by
  have h :=
    batchMatmul (Shape.CanBroadcastTo.refl .scalar) (Shape.CanBroadcastTo.refl .scalar) hf hg
  simp only [Tensor.batchMatmul_refl_scalar] at h
  exact h

/-- The projection `MultiheadAttention.project` of the rows of `g` by the weight `f`, by the
product rule (`linearBatchForward` at the zero bias), pulled back by `Linear.batchBackwardWeight`
at the rows `g x` and by `Linear.batchBackwardInput` at the weight `f x`. -/
@[fun_prop]
theorem project {m inDim outDim : Nat} {f : E → Tensor ℝ [outDim, inDim]}
    {g : E → Tensor ℝ [m, inDim]} {Df : E →L[ℝ] Tensor ℝ [outDim, inDim]}
    {Dg : E →L[ℝ] Tensor ℝ [m, inDim]} {bf : Tensor ℝ [outDim, inDim] → E}
    {bg : Tensor ℝ [m, inDim] → E} (hf : HasPullbackAt f Df bf x) (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => MultiheadAttention.project (f y) (g y))
      (((Linear.batchMatvecCLM [m]).flip (g x)).comp Df + (Linear.batchMatvecCLM [m] (f x)).comp Dg)
      (fun δ => bf (Linear.batchBackwardWeight [m] (g x) δ) +
        bg (Linear.batchBackwardInput [m] (f x) δ)) x :=
  (linearBatchForward [m] hf (hasPullbackAt_const (Tensor.zeros [outDim]) x) hg).congr_deriv
    (by rw [ContinuousLinearMap.comp_zero, add_zero]) fun _ => add_zero _

/-- The slice `i` along the leading axis of a map: the derivative is `unstackCLM i` after `Df`,
and the pullback places `δ` at the index `i`. -/
@[fun_prop]
theorem unstack {k : Nat} {s : Shape} {f : E → Tensor ℝ (k :: s)}
    {Df : E →L[ℝ] Tensor ℝ (k :: s)} {bf : Tensor ℝ (k :: s) → E} (i : Fin k)
    (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => (f y).unstack i) ((Tensor.unstackCLM i).comp Df)
      (fun δ => bf (Tensor.stackLeading fun j => if j = i then δ else 0)) x := by
  simpa only [Tensor.unstackCLM_apply] using
    clm (Tensor.unstackCLM i) (fun δ => Tensor.stackLeading fun j => if j = i then δ else 0)
      (Tensor.inner_unstack i) hf

/-- The stack of `m` maps along a leading axis: the derivative stacks their derivatives, and the
pullback adds their pullbacks at the slices of `δ`. -/
theorem stack {m : Nat} {s : Shape} {g : Fin m → E → Tensor ℝ s}
    {D : Fin m → E →L[ℝ] Tensor ℝ s} {b : Fin m → Tensor ℝ s → E}
    (h : ∀ i, HasPullbackAt (g i) (D i) (b i) x) :
    HasPullbackAt (fun y => Tensor.stackLeading fun i => g i y)
      ((Tensor.stackCLM m s).comp (ContinuousLinearMap.pi D))
      (fun δ => ∑ i, b i (δ.unstack i)) x where
  hasFDerivAt := (Tensor.stackCLM m s).hasFDerivAt.comp x
    (hasFDerivAt_pi.2 fun i => (h i).hasFDerivAt)
  inner_eq u δ := by
    show ⟪(Tensor.stackCLM m s).comp (ContinuousLinearMap.pi D) u, δ⟫ =
      ⟪u, ∑ i, b i (δ.unstack i)⟫
    rw [ContinuousLinearMap.comp_apply, Tensor.stackCLM_apply, Tensor.inner_eq_sum_unstack,
      inner_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Tensor.unstack_stackLeading, ContinuousLinearMap.pi_apply]
    exact (h i).inner_eq u (δ.unstack i)

/-- A map `F` of a shared argument and one slice, applied to every slice along a leading axis:
when `F` has the pullback `b i` at the slice `i`, the stack has the pullback that adds the shared
components of the `b i` and stacks their slice components. -/
theorem stackSlices {Θ : Type*} [NormedAddCommGroup Θ] [InnerProductSpace ℝ Θ] {m : Nat}
    {s t : Shape} {F : WithLp 2 (Θ × Tensor ℝ s) → Tensor ℝ t} {θ : Θ}
    {x : Tensor ℝ (m :: s)} {D : Fin m → WithLp 2 (Θ × Tensor ℝ s) →L[ℝ] Tensor ℝ t}
    {b : Fin m → Tensor ℝ t → WithLp 2 (Θ × Tensor ℝ s)}
    (h : ∀ i, HasPullbackAt F (D i) (b i) (WithLp.toLp 2 (θ, x.unstack i))) :
    HasPullbackAt (fun p : WithLp 2 (Θ × Tensor ℝ (m :: s)) =>
        Tensor.stackLeading fun i => F (WithLp.toLp 2 (p.fst, p.snd.unstack i)))
      (fderiv ℝ (fun p : WithLp 2 (Θ × Tensor ℝ (m :: s)) =>
        Tensor.stackLeading fun i => F (WithLp.toLp 2 (p.fst, p.snd.unstack i)))
            (WithLp.toLp 2 (θ, x)))
      (fun δ => WithLp.toLp 2 (∑ i, (b i (δ.unstack i)).fst,
        Tensor.stackLeading fun i => (b i (δ.unstack i)).snd)) (WithLp.toLp 2 (θ, x)) := by
  have hid := hasPullbackAt_id (WithLp.toLp 2 (θ, x))
  have hs := HasPullbackAt.stack fun i => HasPullbackAt.comp
    (f := fun p : WithLp 2 (Θ × Tensor ℝ (m :: s)) => WithLp.toLp 2 (p.fst, p.snd.unstack i))
    (x := WithLp.toLp 2 (θ, x)) (h i) (hid.fst.toLp_prod (hid.snd.unstack i))
  refine hs.congr_deriv hs.hasFDerivAt.fderiv.symm fun δ => ?_
  simp only [← WithLp.toLp_add, Prod.mk_add_mk, add_zero, zero_add, ← WithLp.toLp_sum]
  congr 1
  refine Prod.ext ?_ ?_
  · simp only [Prod.fst_sum]
  · simp only [Prod.snd_sum, Tensor.sum_stackLeading_ite]

end HasPullbackAt

namespace Attention

section Heads

variable {numHeads nQ nK d : Nat}

/-- The pullback of scaled dot-product attention on every head: the slice `h` of each component
is the corresponding component of `Tensor.scaledDotProductAttentionBackward` without batch axes of
head `h` at the slice `h` of `δ`. -/
def headsBackward (scale : ℝ) (mask : Option (Tensor Bool [nQ, nK]))
    (QH : Tensor ℝ [numHeads, nQ, d]) (KH VH : Tensor ℝ [numHeads, nK, d])
    (δ : Tensor ℝ [numHeads, nQ, d]) : WithLp 2 (Tensor ℝ [numHeads, nQ, d] ×
      WithLp 2 (Tensor ℝ [numHeads, nK, d] × Tensor ℝ [numHeads, nK, d])) :=
  WithLp.toLp 2
    (Tensor.stackLeading fun h => (Tensor.scaledDotProductAttentionBackward (batch := [])
        (QH.unstack h) (KH.unstack h) (VH.unstack h) scale mask none (δ.unstack h)).1,
      WithLp.toLp 2
        (Tensor.stackLeading fun h => (Tensor.scaledDotProductAttentionBackward (batch := [])
            (QH.unstack h) (KH.unstack h) (VH.unstack h) scale mask none (δ.unstack h)).2.1,
          Tensor.stackLeading fun h => (Tensor.scaledDotProductAttentionBackward (batch := [])
            (QH.unstack h) (KH.unstack h) (VH.unstack h) scale mask none (δ.unstack h)).2.2.1))

/-- Over the reals, scaled dot-product attention on every head is differentiable jointly in the
query, key and value heads at every scale and mask, and `headsBackward` is its pullback. -/
theorem hasPullbackAt_heads (scale : ℝ) (mask : Option (Tensor Bool [nQ, nK]))
    (QH : Tensor ℝ [numHeads, nQ, d]) (KH VH : Tensor ℝ [numHeads, nK, d]) :
    HasPullbackAt (fun p : WithLp 2 (Tensor ℝ [numHeads, nQ, d] ×
        WithLp 2 (Tensor ℝ [numHeads, nK, d] × Tensor ℝ [numHeads, nK, d])) =>
        Tensor.stackLeading fun h => Tensor.scaledDotProductAttention (batch := [])
          (p.fst.unstack h) (p.snd.fst.unstack h) (p.snd.snd.unstack h) scale mask)
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ [numHeads, nQ, d] ×
          WithLp 2 (Tensor ℝ [numHeads, nK, d] × Tensor ℝ [numHeads, nK, d])) =>
          Tensor.stackLeading fun h => Tensor.scaledDotProductAttention (batch := [])
            (p.fst.unstack h) (p.snd.fst.unstack h) (p.snd.snd.unstack h) scale mask)
        (WithLp.toLp 2 (QH, WithLp.toLp 2 (KH, VH))))
      (headsBackward scale mask QH KH VH) (WithLp.toLp 2 (QH, WithLp.toLp 2 (KH, VH))) := by
  have hid := hasPullbackAt_id (WithLp.toLp 2 (QH, WithLp.toLp 2 (KH, VH)))
  have hs := HasPullbackAt.stack fun h => HasPullbackAt.comp
    (f := fun y : WithLp 2 (Tensor ℝ [numHeads, nQ, d] ×
        WithLp 2 (Tensor ℝ [numHeads, nK, d] × Tensor ℝ [numHeads, nK, d])) =>
      WithLp.toLp 2 (y.fst.unstack h, WithLp.toLp 2 (y.snd.fst.unstack h, y.snd.snd.unstack h)))
    (x := WithLp.toLp 2 (QH, WithLp.toLp 2 (KH, VH)))
    (hasPullbackAt_scaledDotProductAttention (batch := []) scale mask (QH.unstack h)
      (KH.unstack h) (VH.unstack h))
    ((hid.fst.unstack h).toLp_prod ((hid.snd.fst.unstack h).toLp_prod (hid.snd.snd.unstack h)))
  refine hs.congr_deriv hs.hasFDerivAt.fderiv.symm fun δ => ?_
  simp only [headsBackward, ← WithLp.toLp_add, Prod.mk_add_mk, add_zero, zero_add,
    ← WithLp.toLp_sum]
  congr 1
  refine Prod.ext ?_ ?_
  · simp only [Prod.fst_sum, Tensor.sum_stackLeading_ite]
    rfl
  · simp only [Prod.snd_sum, ← WithLp.toLp_sum]
    congr 1
    refine Prod.ext ?_ ?_
    · simp only [Prod.fst_sum, Tensor.sum_stackLeading_ite]
      rfl
    · simp only [Prod.snd_sum, Tensor.sum_stackLeading_ite]
      rfl

end Heads

end Attention

namespace HasPullbackAt

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {x : E}

/-- Scaled dot-product attention on every head of three maps: the pullback applies
`headsBackward`. -/
@[fun_prop]
theorem attentionHeads {numHeads nQ nK d : Nat} (scale : ℝ)
    (mask : Option (Tensor Bool [nQ, nK])) {f : E → Tensor ℝ [numHeads, nQ, d]}
    {g k : E → Tensor ℝ [numHeads, nK, d]} {Df : E →L[ℝ] Tensor ℝ [numHeads, nQ, d]}
    {Dg Dk : E →L[ℝ] Tensor ℝ [numHeads, nK, d]} {bf : Tensor ℝ [numHeads, nQ, d] → E}
    {bg bk : Tensor ℝ [numHeads, nK, d] → E} (hf : HasPullbackAt f Df bf x)
    (hg : HasPullbackAt g Dg bg x) (hk : HasPullbackAt k Dk bk x) :
    HasPullbackAt (fun y => Tensor.stackLeading fun h => Tensor.scaledDotProductAttention
          (batch := []) ((f y).unstack h) ((g y).unstack h) ((k y).unstack h) scale mask)
      (fderiv ℝ (fun y => Tensor.stackLeading fun h => Tensor.scaledDotProductAttention
          (batch := []) ((f y).unstack h) ((g y).unstack h) ((k y).unstack h) scale mask) x)
      (fun δ => bf (Attention.headsBackward scale mask (f x) (g x) (k x) δ).fst +
        (bg (Attention.headsBackward scale mask (f x) (g x) (k x) δ).snd.fst +
          bk (Attention.headsBackward scale mask (f x) (g x) (k x) δ).snd.snd)) x := by
  have h := HasPullbackAt.comp (f := fun y => WithLp.toLp 2 (f y, WithLp.toLp 2 (g y, k y)))
    (x := x) (Attention.hasPullbackAt_heads scale mask (f x) (g x) (k x))
    (hf.toLp_prod (hg.toLp_prod hk))
  exact h.congr_deriv h.hasFDerivAt.fderiv.symm fun _ => rfl

end HasPullbackAt

namespace MultiheadAttention

variable {n numHeads dModel headDim : Nat}

/-- The four projections of multi-head attention as one point of a Euclidean space, in the order
query, key, value, output. -/
abbrev Params (numHeads dModel headDim : Nat) : Type :=
  WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
    WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
      WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] × Tensor ℝ [dModel, numHeads * headDim])))

/-- The projections of `mha` as a point of `Params`. -/
def toParams (mha : MultiheadAttention ℝ numHeads dModel headDim) :
    Params numHeads dModel headDim :=
  WithLp.toLp 2 (mha.queryWeight, WithLp.toLp 2 (mha.keyWeight,
    WithLp.toLp 2 (mha.valueWeight, mha.outputWeight)))

/-- The point of the fieldwise sum of two records is the sum of their points. -/
theorem toParams_add (a b : MultiheadAttention ℝ numHeads dModel headDim) :
    toParams (a.add b) = toParams a + toParams b :=
  rfl

/-- The point of `MultiheadAttention.sum` of a list is the sum of the points of its entries. -/
theorem toParams_sum (mha : MultiheadAttention ℝ numHeads dModel headDim)
    (L : List (MultiheadAttention ℝ numHeads dModel headDim)) :
    toParams (mha.sum L) = (L.map toParams).sum := by
  cases L with
  | nil =>
    rw [List.map_nil, List.sum_nil]
    repeat' (first
      | refine withLp_prod_ext ?_ ?_
      | refine Tensor.ext fun _ => ?_)
    all_goals simp only [toParams, MultiheadAttention.sum, WithLp.toLp_fst, WithLp.toLp_snd,
      WithLp.zero_fst, WithLp.zero_snd, Tensor.map_apply, Tensor.zero_apply]
  | cons first rest =>
    rw [MultiheadAttention.sum, List.map_cons, List.sum_cons]
    induction rest generalizing first with
    | nil => rw [List.foldl_nil, List.map_nil, List.sum_nil, add_zero]
    | cons a rest ih =>
      rw [List.foldl_cons, ih, toParams_add, List.map_cons, List.sum_cons, add_assoc]

/-- The sum of the points of the entries of `L.flatMap g` adds over `L` the sums of the points of
the entries of `g a`. -/
theorem sum_map_toParams_flatMap {β : Type*} (L : List β)
    (g : β → List (MultiheadAttention ℝ numHeads dModel headDim)) :
    ((L.flatMap g).map toParams).sum = (L.map fun a => ((g a).map toParams).sum).sum := by
  induction L with
  | nil => rfl
  | cons a L ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons]

/-- Over the reals, self-attention of one sequence is differentiable jointly in the projections
and the sequence, and the stored backward is its pullback. -/
theorem hasPullbackAt_forward (mask : Option (Tensor Bool [n, n]))
    (θ : Params numHeads dModel headDim) (x : Tensor ℝ [n, dModel]) :
    HasPullbackAt (fun p : WithLp 2 (Params numHeads dModel headDim × Tensor ℝ [n, dModel]) =>
        forward ⟨p.fst.fst, p.fst.snd.fst, p.fst.snd.snd.fst, p.fst.snd.snd.snd⟩ p.snd
          p.snd mask)
      (fderiv ℝ (fun p : WithLp 2 (Params numHeads dModel headDim × Tensor ℝ [n, dModel]) =>
        forward ⟨p.fst.fst, p.fst.snd.fst, p.fst.snd.snd.fst, p.fst.snd.snd.snd⟩ p.snd
          p.snd mask) (WithLp.toLp 2 (θ, x)))
      (fun δ => WithLp.toLp 2
        (toParams (backward ⟨θ.fst, θ.snd.fst, θ.snd.snd.fst, θ.snd.snd.snd⟩ x mask
          δ).parameters,
          (backward ⟨θ.fst, θ.snd.fst, θ.snd.snd.fst, θ.snd.snd.snd⟩ x mask δ).input))
      (WithLp.toLp 2 (θ, x)) := by
  have hid := hasPullbackAt_id (WithLp.toLp 2 (θ, x))
  have hx := hid.snd
  have hq := (hid.fst.fst.project hx).splitHeads (numHeads := numHeads) (headDim := headDim)
  have hk := (hid.fst.snd.fst.project hx).splitHeads (numHeads := numHeads) (headDim := headDim)
  have hv := (hid.fst.snd.snd.fst.project hx).splitHeads (numHeads := numHeads)
    (headDim := headDim)
  have hout := hid.fst.snd.snd.snd.project
    (HasPullbackAt.attentionHeads (1 / Attention.scaleDenominator (α := ℝ) headDim) mask
      hq hk hv).combineHeads
  refine hout.congr_deriv hout.hasFDerivAt.fderiv.symm fun δ => ?_
  simp only [toParams, ← WithLp.toLp_add, Prod.mk_add_mk, add_zero, zero_add]
  rw [← add_assoc]
  rfl

/-- Over the reals, self-attention of every sequence along the leading axes `batch` is
differentiable jointly in the shared projections and the input, and its pullback is
`batchBackward` with the parameter gradients of the sequences added. -/
theorem hasPullbackAt_mapLeading (mask : Option (Tensor Bool [n, n]))
    (batch : Shape) (θ : Params numHeads dModel headDim) (x : Tensor ℝ (batch ++ [n, dModel])) :
    HasPullbackAt
      (fun p : WithLp 2 (Params numHeads dModel headDim × Tensor ℝ (batch ++ [n, dModel])) =>
        Tensor.mapLeading batch (fun z => forward
          ⟨p.fst.fst, p.fst.snd.fst, p.fst.snd.snd.fst, p.fst.snd.snd.snd⟩ z z mask) p.snd)
      (fderiv ℝ
        (fun p : WithLp 2 (Params numHeads dModel headDim × Tensor ℝ (batch ++ [n, dModel])) =>
          Tensor.mapLeading batch (fun z => forward
            ⟨p.fst.fst, p.fst.snd.fst, p.fst.snd.snd.fst, p.fst.snd.snd.snd⟩ z z mask) p.snd)
        (WithLp.toLp 2 (θ, x)))
      (fun δ => WithLp.toLp 2
        (((batchBackward ⟨θ.fst, θ.snd.fst, θ.snd.snd.fst, θ.snd.snd.snd⟩ mask batch x
          δ).2.map toParams).sum,
          (batchBackward ⟨θ.fst, θ.snd.fst, θ.snd.snd.fst, θ.snd.snd.snd⟩ mask batch x
            δ).1))
      (WithLp.toLp 2 (θ, x)) := by
  induction batch with
  | scalar =>
    refine (hasPullbackAt_forward mask θ x).congr_deriv rfl fun δ => ?_
    rw [batchBackward_scalar]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
  | dim m rest ih =>
    refine (HasPullbackAt.stackSlices (F := fun p : WithLp 2 (Params numHeads dModel headDim ×
        Tensor ℝ (rest ++ [n, dModel])) => Tensor.mapLeading rest (fun z => forward
          ⟨p.fst.fst, p.fst.snd.fst, p.fst.snd.snd.fst, p.fst.snd.snd.snd⟩ z z mask) p.snd)
        fun i => ih (x.unstack i)).congr_deriv rfl fun δ => ?_
    rw [batchBackward_dim]
    simp only [WithLp.toLp_fst, WithLp.toLp_snd, sum_map_toParams_flatMap, List.map_ofFn,
      List.sum_ofFn, Function.comp_apply]

end MultiheadAttention

namespace HasPullbackAt

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {x : E}

/-- Multi-head self-attention of every sequence along the leading axes `batch`, with the four
projections and the input given by maps: the pullback applies `batchBackward` and adds the
parameter gradients of the sequences with `MultiheadAttention.sum`. -/
@[fun_prop]
theorem multiheadAttention {batch : Shape} {n numHeads dModel headDim : Nat}
    (mask : Option (Tensor Bool [n, n])) {fq fk fv : E → Tensor ℝ [numHeads * headDim, dModel]}
    {fo : E → Tensor ℝ [dModel, numHeads * headDim]} {fx : E → Tensor ℝ (batch ++ [n, dModel])}
    {Dq Dk Dv : E →L[ℝ] Tensor ℝ [numHeads * headDim, dModel]}
    {Do : E →L[ℝ] Tensor ℝ [dModel, numHeads * headDim]}
    {Dx : E →L[ℝ] Tensor ℝ (batch ++ [n, dModel])}
    {bq bk bv : Tensor ℝ [numHeads * headDim, dModel] → E}
    {bo : Tensor ℝ [dModel, numHeads * headDim] → E} {bx : Tensor ℝ (batch ++ [n, dModel]) → E}
    (hq : HasPullbackAt fq Dq bq x) (hk : HasPullbackAt fk Dk bk x)
    (hv : HasPullbackAt fv Dv bv x) (ho : HasPullbackAt fo Do bo x)
    (hx : HasPullbackAt fx Dx bx x) :
    HasPullbackAt (fun y => Tensor.mapLeading batch (fun z => MultiheadAttention.forward
        ⟨fq y, fk y, fv y, fo y⟩ z z mask) (fx y))
      (fderiv ℝ (fun y => Tensor.mapLeading batch (fun z => MultiheadAttention.forward
        ⟨fq y, fk y, fv y, fo y⟩ z z mask) (fx y)) x)
      (fun δ =>
        bq (MultiheadAttention.sum ⟨fq x, fk x, fv x, fo x⟩ (MultiheadAttention.batchBackward
          ⟨fq x, fk x, fv x, fo x⟩ mask batch (fx x) δ).2).queryWeight +
        (bk (MultiheadAttention.sum ⟨fq x, fk x, fv x, fo x⟩ (MultiheadAttention.batchBackward
          ⟨fq x, fk x, fv x, fo x⟩ mask batch (fx x) δ).2).keyWeight +
        (bv (MultiheadAttention.sum ⟨fq x, fk x, fv x, fo x⟩ (MultiheadAttention.batchBackward
          ⟨fq x, fk x, fv x, fo x⟩ mask batch (fx x) δ).2).valueWeight +
        bo (MultiheadAttention.sum ⟨fq x, fk x, fv x, fo x⟩ (MultiheadAttention.batchBackward
          ⟨fq x, fk x, fv x, fo x⟩ mask batch (fx x) δ).2).outputWeight)) +
        bx (MultiheadAttention.batchBackward ⟨fq x, fk x, fv x, fo x⟩ mask batch (fx x)
          δ).1) x := by
  have h := HasPullbackAt.comp
    (f := fun y => WithLp.toLp 2 (WithLp.toLp 2 (fq y, WithLp.toLp 2 (fk y,
      WithLp.toLp 2 (fv y, fo y))), fx y)) (x := x)
    (MultiheadAttention.hasPullbackAt_mapLeading mask batch
      (WithLp.toLp 2 (fq x, WithLp.toLp 2 (fk x, WithLp.toLp 2 (fv x, fo x)))) (fx x))
    ((hq.toLp_prod (hk.toLp_prod (hv.toLp_prod ho))).toLp_prod hx)
  refine h.congr_deriv h.hasFDerivAt.fderiv.symm fun δ => ?_
  simp only [WithLp.toLp_fst, WithLp.toLp_snd]
  rw [← MultiheadAttention.toParams_sum ⟨fq x, fk x, fv x, fo x⟩]
  simp only [MultiheadAttention.toParams, WithLp.toLp_fst, WithLp.toLp_snd]

end HasPullbackAt

namespace Op

/-- At every leading shape, mask (`masked` and its value `ms` at the Boolean port) and matrix
sizes, attention after its score product without a multiplier is differentiable jointly in the
scores and the value, and its stored backward is the adjoint of the derivative
(`Attention.hasPullbackAt_attentionFromScores`). -/
@[op_cert TorchLean.Op.attentionFromScores derivative 0 1]
theorem attentionFromScores_unweighted_backward_eq_adjoint {batch : Shape} {rows keys width : Nat}
    (masking : Op.Masking) (ms : Port.Values ℝ (Op.maskPorts masking [rows, keys]))
    (s : Tensor ℝ (batch ++ [rows, keys])) (v : Tensor ℝ (batch ++ [keys, width]))
    (δ : Tensor ℝ (batch ++ [rows, width])) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
          Tensor ℝ (batch ++ [keys, width])) =>
        (((Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
            (width := width) masking .unweighted).rule? (α := ℝ)
          |>.get rfl).forward (p.fst, p.snd, ms)).1)
      (WithLp.toLp 2 (s, v)) ∧
    WithLp.toLp 2
        ((((Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
            (width := width) masking .unweighted).rule? (α := ℝ)
          |>.get rfl).backward (s, v, ms) (δ, ())).1,
        (((Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
            (width := width) masking .unweighted).rule? (α := ℝ)
          |>.get rfl).backward (s, v, ms) (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ (batch ++ [rows, keys]) ×
          Tensor ℝ (batch ++ [keys, width])) =>
        (((Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
            (width := width) masking .unweighted).rule? (α := ℝ)
          |>.get rfl).forward (p.fst, p.snd, ms)).1)
        (WithLp.toLp 2 (s, v))).adjoint δ :=
  (Attention.hasPullbackAt_attentionFromScores (Op.maskOf masking ms) s v).derivCert rfl

/-- With no leading axes, multi-head attention is differentiable jointly in the four projections
and the input, with or without its mask input, and its stored backward is the adjoint of the
derivative. -/
theorem multiheadAttention_single_backward_eq_adjoint {n numHeads dModel headDim : Nat}
    (h1 : n ≠ 0) (masking : Op.Masking)
    (ms : Port.Values ℝ (Op.maskPorts masking [n, n]))
    (wq wk wv : Tensor ℝ [numHeads * headDim, dModel])
    (wo : Tensor ℝ [dModel, numHeads * headDim]) (x δ : Tensor ℝ [n, dModel]) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
          WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
            WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
              WithLp 2 (Tensor ℝ [dModel, numHeads * headDim] × Tensor ℝ [n, dModel])))) =>
        (((Op.multiheadAttention (batch := []) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd.fst, p.snd.snd.snd.fst, p.snd.snd.snd.snd, ms)).1)
      (WithLp.toLp 2 (wq, WithLp.toLp 2 (wk, WithLp.toLp 2 (wv, WithLp.toLp 2 (wo, x))))) ∧
    WithLp.toLp 2
        ((((Op.multiheadAttention (batch := []) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).backward
          (wq, wk, wv, wo, x, ms) (δ, ())).1,
        WithLp.toLp 2
          ((((Op.multiheadAttention (batch := []) (numHeads := numHeads) (dModel := dModel)
            (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).backward
            (wq, wk, wv, wo, x, ms) (δ, ())).2.1,
          WithLp.toLp 2
            ((((Op.multiheadAttention (batch := []) (numHeads := numHeads) (dModel := dModel)
              (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).backward
              (wq, wk, wv, wo, x, ms) (δ, ())).2.2.1,
            WithLp.toLp 2
              ((((Op.multiheadAttention (batch := []) (numHeads := numHeads) (dModel := dModel)
                (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).backward
                (wq, wk, wv, wo, x, ms) (δ, ())).2.2.2.1,
              (((Op.multiheadAttention (batch := []) (numHeads := numHeads) (dModel := dModel)
                (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).backward
                (wq, wk, wv, wo, x, ms) (δ, ())).2.2.2.2.1)))) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
          WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
            WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
              WithLp 2 (Tensor ℝ [dModel, numHeads * headDim] × Tensor ℝ [n, dModel])))) =>
        (((Op.multiheadAttention (batch := []) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd.fst, p.snd.snd.snd.fst, p.snd.snd.snd.snd, ms)).1)
        (WithLp.toLp 2 (wq, WithLp.toLp 2 (wk, WithLp.toLp 2 (wv,
          WithLp.toLp 2 (wo, x)))))).adjoint δ := by
  have hid := hasPullbackAt_id
    (WithLp.toLp 2 (wq, WithLp.toLp 2 (wk, WithLp.toLp 2 (wv, WithLp.toLp 2 (wo, x)))))
  have hx := hid.snd.snd.snd.snd
  have hq := (hid.fst.project hx).splitHeads (numHeads := numHeads) (headDim := headDim)
  have hk := (hid.snd.fst.project hx).splitHeads (numHeads := numHeads) (headDim := headDim)
  have hv := (hid.snd.snd.fst.project hx).splitHeads (numHeads := numHeads) (headDim := headDim)
  have hheads := HasPullbackAt.comp
    (f := fun y : WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
        WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
          WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
            WithLp 2 (Tensor ℝ [dModel, numHeads * headDim] × Tensor ℝ [n, dModel])))) =>
      WithLp.toLp 2
        (MultiheadAttention.splitHeads
          (MultiheadAttention.project y.fst y.snd.snd.snd.snd) numHeads headDim rfl,
        WithLp.toLp 2
          (MultiheadAttention.splitHeads
            (MultiheadAttention.project y.snd.fst y.snd.snd.snd.snd) numHeads headDim rfl,
          MultiheadAttention.splitHeads
            (MultiheadAttention.project y.snd.snd.fst y.snd.snd.snd.snd) numHeads headDim rfl)))
    (x := WithLp.toLp 2 (wq, WithLp.toLp 2 (wk, WithLp.toLp 2 (wv, WithLp.toLp 2 (wo, x)))))
    (Attention.hasPullbackAt_heads (1 / Attention.scaleDenominator (α := ℝ) headDim)
      (Op.maskOf masking ms)
      (MultiheadAttention.splitHeads (MultiheadAttention.project wq x) numHeads headDim rfl)
      (MultiheadAttention.splitHeads (MultiheadAttention.project wk x) numHeads headDim rfl)
      (MultiheadAttention.splitHeads (MultiheadAttention.project wv x) numHeads headDim rfl))
    (hq.toLp_prod (hk.toLp_prod hv))
  have hout := hid.snd.snd.snd.fst.project hheads.combineHeads
  refine hout.derivCert ?_
  simp only [← WithLp.toLp_add, Prod.mk_add_mk, add_zero, zero_add]
  rw [← add_assoc]
  rfl

/-- At every leading shape, mask (`masked` and its value `ms` at the Boolean port) and size,
multi-head self-attention is differentiable jointly in
the four projections and the input, and its stored backward is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.multiheadAttention derivative 0 1 2 3 4]
theorem multiheadAttention_backward_eq_adjoint {batch : Shape} {n numHeads dModel headDim : Nat}
    (h1 : n ≠ 0) (masking : Op.Masking)
    (ms : Port.Values ℝ (Op.maskPorts masking [n, n]))
    (wq wk wv : Tensor ℝ [numHeads * headDim, dModel])
    (wo : Tensor ℝ [dModel, numHeads * headDim]) (x δ : Tensor ℝ (batch ++ [n, dModel])) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
          WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
            WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
              WithLp 2 (Tensor ℝ [dModel, numHeads * headDim] ×
                Tensor ℝ (batch ++ [n, dModel]))))) =>
        (((Op.multiheadAttention (batch := batch) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd.fst, p.snd.snd.snd.fst, p.snd.snd.snd.snd, ms)).1)
      (WithLp.toLp 2 (wq, WithLp.toLp 2 (wk, WithLp.toLp 2 (wv, WithLp.toLp 2 (wo, x))))) ∧
    WithLp.toLp 2
        ((((Op.multiheadAttention (batch := batch) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).backward
          (wq, wk, wv, wo, x, ms) (δ, ())).1,
        WithLp.toLp 2
          ((((Op.multiheadAttention (batch := batch) (numHeads := numHeads) (dModel := dModel)
            (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).backward
            (wq, wk, wv, wo, x, ms) (δ, ())).2.1,
          WithLp.toLp 2
            ((((Op.multiheadAttention (batch := batch) (numHeads := numHeads)
              (dModel := dModel) (headDim := headDim) h1 masking).rule? (α := ℝ)
              |>.get rfl).backward
              (wq, wk, wv, wo, x, ms) (δ, ())).2.2.1,
            WithLp.toLp 2
              ((((Op.multiheadAttention (batch := batch) (numHeads := numHeads)
                (dModel := dModel) (headDim := headDim) h1 masking).rule? (α := ℝ)
                |>.get rfl).backward (wq, wk, wv, wo, x, ms) (δ, ())).2.2.2.1,
              (((Op.multiheadAttention (batch := batch) (numHeads := numHeads)
                (dModel := dModel) (headDim := headDim) h1 masking).rule? (α := ℝ)
                |>.get rfl).backward (wq, wk, wv, wo, x, ms) (δ, ())).2.2.2.2.1)))) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
          WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
            WithLp 2 (Tensor ℝ [numHeads * headDim, dModel] ×
              WithLp 2 (Tensor ℝ [dModel, numHeads * headDim] ×
                Tensor ℝ (batch ++ [n, dModel]))))) =>
        (((Op.multiheadAttention (batch := batch) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd.fst, p.snd.snd.snd.fst, p.snd.snd.snd.snd, ms)).1)
        (WithLp.toLp 2 (wq, WithLp.toLp 2 (wk, WithLp.toLp 2 (wv,
          WithLp.toLp 2 (wo, x)))))).adjoint δ := by
  op_deriv

end Op

end

end TorchLean
