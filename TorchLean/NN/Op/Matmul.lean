/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Attention.Adjoint
public import TorchLean.NN.Tactic.OpDeriv
public import TorchLean.Tensor.Op.Table.Linear
public import TorchLean.NN.Gradients.Linear
public import TorchLean.NN.Op.Certificates
public import TorchLean.Tensor.Op.Cert
public import TorchLean.Tensor.Operations

/-!
# Pullbacks of matrix products

We prove that the stored backward maps of `Op.matmul`, `Op.scaledMatmul` and `Op.linear` are the
adjoints of the derivatives of their forward maps. The derivative is taken jointly in both operands
of `Op.matmul` and `Op.scaledMatmul`, with the scale of `Op.scaledMatmul` held fixed, and jointly in
the weights, the bias and the input of `Op.linear`. Each product is a continuous bilinear map,
built from two transpose identities that pair the product with a component of the stored backward
map, and `HasPullbackAt.bilin` turns each such map into a `fun_prop` composition rule.

For `Op.matmul` and `Op.scaledMatmul` the transpose identities reduce to the matrix identities
`dot_matmul_right_adjoint` and `dot_matmul_left_adjoint` by induction on the batch prefix,
and to `inner_broadcast` for the broadcast batch prefixes. For `Op.linear` we write the forward map
over a leading shape as the matrix-vector product with the weights at every leading index plus the
bias repeated at every leading index. The transpose in the input maps `Linear.backwardInput` over
the leading shape. The transpose in the weights is the outer product at the empty leading shape;
at a leading shape of positive rank it flattens the leading shape to one axis and applies
`dot_matmul_left_adjoint`. The transpose of the repeated bias is `Linear.batchBackwardBias`. The
certificates follow from the composition rules: `op_deriv` proves those of `Op.matmul`,
`Op.scaledMatmul` and `Op.contract`, and `fun_prop` that of `Op.linear` at every leading shape.
The same transpose identities show that the forward-mode rule of `Op.linear` is adjoint to its
three pullbacks at every leading shape (`Op.linear_jvp_adjoint`, `algebraic`).

The same construction gives continuous bilinear maps and `fun_prop` rules for the common-batch
product `matmulCommonBatch` and for the general contraction `Tensor.contract`, and the joint
certificate of `Op.contract` in both operands. The `op_deriv_simps` lemmas state that
`batchMatmulBackward`, `Linear.backwardInput` and `Linear.batchBackwardWeight` are linear in
the cotangent, each by the laws of `linearOfTranspose` at the transpose identity of its component.
The two-dimensional copies, with the broadcast `Shape.CanBroadcastTo.refl .scalar`, are instances
of the batched lemmas kept for `simp`, which does not unify `.scalar ++ [m, n]` with `[m, n]`.
-/

@[expose] public section

open scoped RealInnerProductSpace

namespace TorchLean

section Builders

variable {F G H : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [NormedAddCommGroup G] [InnerProductSpace ℝ G] [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- A map `L` with a transpose `T` (`⟪L u, δ⟫ = ⟪u, T δ⟫`) on a finite-dimensional space, as a
continuous linear map: `L` is the linear map `linearOfTranspose` of `T`, whose transpose it is. -/
noncomputable def clmOfTranspose [FiniteDimensional ℝ F] (L : F → G) (T : G → F)
    (h : ∀ u δ, ⟪L u, δ⟫ = ⟪u, T δ⟫) : F →L[ℝ] G :=
  let linear := linearOfTranspose T L fun δ u => by rw [real_inner_comm, ← h, real_inner_comm]
  ⟨linear, linear.continuous_of_finiteDimensional⟩

/-- `clmOfTranspose L T h` applied to `u` is `L u`. -/
@[simp] theorem clmOfTranspose_apply [FiniteDimensional ℝ F] (L : F → G) (T : G → F)
    (h : ∀ u δ, ⟪L u, δ⟫ = ⟪u, T δ⟫) (u : F) : clmOfTranspose L T h u = L u :=
  rfl

/-- A map `B` of two arguments with transposes `TL` and `TR` in each of them, on
finite-dimensional spaces, as a continuous bilinear map. -/
noncomputable def clm₂OfTranspose [FiniteDimensional ℝ F] [FiniteDimensional ℝ G]
    (B : F → G → H) (TL : G → H → F) (TR : F → H → G)
    (hL : ∀ u v δ, ⟪B u v, δ⟫ = ⟪u, TL v δ⟫) (hR : ∀ u v δ, ⟪B u v, δ⟫ = ⟪v, TR u δ⟫) :
    F →L[ℝ] G →L[ℝ] H :=
  let linear : F →ₗ[ℝ] G →L[ℝ] H :=
    { toFun := fun u => clmOfTranspose (B u) (TR u) (hR u)
      map_add' := fun u u' => ContinuousLinearMap.ext fun v => ext_inner_right ℝ fun δ => by
        rw [IsAddApply.add_apply, clmOfTranspose_apply, clmOfTranspose_apply, clmOfTranspose_apply,
          inner_add_left, hL, hL, hL, inner_add_left]
      map_smul' := fun c u => ContinuousLinearMap.ext fun v => ext_inner_right ℝ fun δ => by
        rw [RingHom.id_apply, IsSMulApply.smul_apply, clmOfTranspose_apply, clmOfTranspose_apply,
          real_inner_smul_left, hL, hL, real_inner_smul_left] }
  ⟨linear, linear.continuous_of_finiteDimensional⟩

/-- `clm₂OfTranspose B TL TR hL hR` applied to `u` and `v` is `B u v`. -/
@[simp] theorem clm₂OfTranspose_apply [FiniteDimensional ℝ F] [FiniteDimensional ℝ G]
    (B : F → G → H) (TL : G → H → F) (TR : F → H → G)
    (hL : ∀ u v δ, ⟪B u v, δ⟫ = ⟪u, TL v δ⟫) (hR : ∀ u v δ, ⟪B u v, δ⟫ = ⟪v, TR u δ⟫) (u : F)
    (v : G) : clm₂OfTranspose B TL TR hL hR u v = B u v :=
  rfl

end Builders

namespace Tensor

variable {batchA batchB batch : Shape} {m n p : Nat}

/-- The inner product of a common-batch matrix product with `C` is the inner product of the left
operand with `C` times the transposed right operand. -/
theorem inner_matmulCommonBatch_left (A : Tensor ℝ (batch ++ [m, n]))
    (B : Tensor ℝ (batch ++ [n, p])) (C : Tensor ℝ (batch ++ [m, p])) :
    ⟪matmulCommonBatch A B, C⟫ =
      ⟪A, matmulCommonBatch C
        (permute B (Shape.adjacentSwap (batch ++ [n, p]) batch.rank) (batch ++ [p, n]))⟫ := by
  rw [← dot_eq_inner, ← dot_eq_inner]
  induction batch with
  | scalar => exact dot_matmul_right_adjoint A B C
  | dim k batch ih =>
    simp only [matmulCommonBatch]
    rw [dot_eq_sum_unstack, dot_eq_sum_unstack]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Tensor.unstack_stackLeading]
    rw [unstack_permute_batch_transpose B _ i]
    exact ih (A.unstack i) (B.unstack i) (C.unstack i)

/-- The inner product of a common-batch matrix product with `C` is the inner product of the right
operand with the transposed left operand times `C`. -/
theorem inner_matmulCommonBatch_right (A : Tensor ℝ (batch ++ [m, n]))
    (B : Tensor ℝ (batch ++ [n, p])) (C : Tensor ℝ (batch ++ [m, p])) :
    ⟪matmulCommonBatch A B, C⟫ =
      ⟪B, matmulCommonBatch
        (permute A (Shape.adjacentSwap (batch ++ [m, n]) batch.rank) (batch ++ [n, m])) C⟫ := by
  rw [← dot_eq_inner, ← dot_eq_inner]
  induction batch with
  | scalar => exact dot_matmul_left_adjoint A B C
  | dim k batch ih =>
    simp only [matmulCommonBatch]
    rw [dot_eq_sum_unstack, dot_eq_sum_unstack]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Tensor.unstack_stackLeading]
    rw [unstack_permute_batch_transpose A _ i]
    exact ih (A.unstack i) (B.unstack i) (C.unstack i)

/-- The common-batch matrix product, as a continuous bilinear map. -/
noncomputable def matmulCommonBatchCLM :
    Tensor ℝ (batch ++ [m, n]) →L[ℝ] Tensor ℝ (batch ++ [n, p]) →L[ℝ]
      Tensor ℝ (batch ++ [m, p]) :=
  clm₂OfTranspose matmulCommonBatch
    (fun B C => matmulCommonBatch C
      (permute B (Shape.adjacentSwap (batch ++ [n, p]) batch.rank) (batch ++ [p, n])))
    (fun A C => matmulCommonBatch
      (permute A (Shape.adjacentSwap (batch ++ [m, n]) batch.rank) (batch ++ [n, m])) C)
    inner_matmulCommonBatch_left inner_matmulCommonBatch_right

/-- `matmulCommonBatchCLM` applied to `A` and `B` is `matmulCommonBatch A B`. -/
@[simp] theorem matmulCommonBatchCLM_apply (A : Tensor ℝ (batch ++ [m, n]))
    (B : Tensor ℝ (batch ++ [n, p])) : matmulCommonBatchCLM A B = matmulCommonBatch A B :=
  rfl

variable (broadcastA : Shape.CanBroadcastTo batchA batch)
  (broadcastB : Shape.CanBroadcastTo batchB batch)

/-- The first component of `batchMatmulBackward` is the transpose of `batchMatmul` in its left
operand: it reads the right operand only, so the left operand `a` it receives is arbitrary. -/
theorem inner_batchMatmul_left (a u : Tensor ℝ (batchA ++ [m, n]))
    (v : Tensor ℝ (batchB ++ [n, p])) (δ : Tensor ℝ (batch ++ [m, p])) :
    ⟪batchMatmul broadcastA broadcastB u v, δ⟫ =
      ⟪u, (batchMatmulBackward broadcastA broadcastB a v δ).1⟫ := by
  simp only [batchMatmul, batchMatmulBackward]
  rw [inner_matmulCommonBatch_left, inner_broadcast]

/-- The second component of `batchMatmulBackward` is the transpose of `batchMatmul` in its right
operand: it reads the left operand only, so the right operand `b` it receives is arbitrary. -/
theorem inner_batchMatmul_right (u : Tensor ℝ (batchA ++ [m, n]))
    (b v : Tensor ℝ (batchB ++ [n, p])) (δ : Tensor ℝ (batch ++ [m, p])) :
    ⟪batchMatmul broadcastA broadcastB u v, δ⟫ =
      ⟪v, (batchMatmulBackward broadcastA broadcastB u b δ).2⟫ := by
  simp only [batchMatmul, batchMatmulBackward]
  rw [inner_matmulCommonBatch_right, inner_broadcast]

/-- The broadcast batched matrix product, as a continuous bilinear map. -/
noncomputable def batchMatmulCLM :
    Tensor ℝ (batchA ++ [m, n]) →L[ℝ] Tensor ℝ (batchB ++ [n, p]) →L[ℝ]
      Tensor ℝ (batch ++ [m, p]) :=
  clm₂OfTranspose (batchMatmul broadcastA broadcastB)
    (fun v δ => (batchMatmulBackward broadcastA broadcastB 0 v δ).1)
    (fun u δ => (batchMatmulBackward broadcastA broadcastB u 0 δ).2)
    (fun u v δ => inner_batchMatmul_left broadcastA broadcastB 0 u v δ)
    (fun u v δ => inner_batchMatmul_right broadcastA broadcastB u 0 v δ)

/-- `batchMatmulCLM` applied to `u` and `v` is `batchMatmul u v`. -/
@[simp] theorem batchMatmulCLM_apply (u : Tensor ℝ (batchA ++ [m, n]))
    (v : Tensor ℝ (batchB ++ [n, p])) :
    batchMatmulCLM broadcastA broadcastB u v = batchMatmul broadcastA broadcastB u v :=
  rfl

section Linearity

variable (a : Tensor ℝ (batchA ++ [m, n])) (b : Tensor ℝ (batchB ++ [n, p]))
  (δ δ' : Tensor ℝ (batch ++ [m, p])) (k : ℝ)

/-- The left component of `batchMatmulBackward` maps a sum of cotangents to the sum of the
components. -/
@[op_deriv_simps] theorem batchMatmulBackward_fst_add :
    (batchMatmulBackward broadcastA broadcastB a b (δ + δ')).1 =
      (batchMatmulBackward broadcastA broadcastB a b δ).1 +
        (batchMatmulBackward broadcastA broadcastB a b δ').1 :=
  (linearOfTranspose _ _ (inner_batchMatmul_left broadcastA broadcastB a · b ·)).map_add δ δ'

/-- The left component of `batchMatmulBackward` commutes with multiplying the cotangent by `k`. -/
@[op_deriv_simps] theorem batchMatmulBackward_fst_smul :
    (batchMatmulBackward broadcastA broadcastB a b (k • δ)).1 =
      k • (batchMatmulBackward broadcastA broadcastB a b δ).1 :=
  (linearOfTranspose _ _ (inner_batchMatmul_left broadcastA broadcastB a · b ·)).map_smul k δ

/-- The left component of `batchMatmulBackward` maps a negated cotangent to the negated component.
-/
@[op_deriv_simps] theorem batchMatmulBackward_fst_neg :
    (batchMatmulBackward broadcastA broadcastB a b (-δ)).1 =
      -(batchMatmulBackward broadcastA broadcastB a b δ).1 :=
  (linearOfTranspose _ _ (inner_batchMatmul_left broadcastA broadcastB a · b ·)).map_neg δ

/-- The left component of `batchMatmulBackward` maps the zero cotangent to zero. -/
@[op_deriv_simps] theorem batchMatmulBackward_fst_zero :
    (batchMatmulBackward broadcastA broadcastB a b 0).1 = 0 :=
  (linearOfTranspose _ _ (inner_batchMatmul_left broadcastA broadcastB a · b ·)).map_zero

/-- The right component of `batchMatmulBackward` maps a sum of cotangents to the sum of the
components. -/
@[op_deriv_simps] theorem batchMatmulBackward_snd_add :
    (batchMatmulBackward broadcastA broadcastB a b (δ + δ')).2 =
      (batchMatmulBackward broadcastA broadcastB a b δ).2 +
        (batchMatmulBackward broadcastA broadcastB a b δ').2 :=
  (linearOfTranspose _ _ (inner_batchMatmul_right broadcastA broadcastB a b · ·)).map_add δ δ'

/-- The right component of `batchMatmulBackward` commutes with multiplying the cotangent by `k`. -/
@[op_deriv_simps] theorem batchMatmulBackward_snd_smul :
    (batchMatmulBackward broadcastA broadcastB a b (k • δ)).2 =
      k • (batchMatmulBackward broadcastA broadcastB a b δ).2 :=
  (linearOfTranspose _ _ (inner_batchMatmul_right broadcastA broadcastB a b · ·)).map_smul k δ

/-- The right component of `batchMatmulBackward` maps a negated cotangent to the negated
component. -/
@[op_deriv_simps] theorem batchMatmulBackward_snd_neg :
    (batchMatmulBackward broadcastA broadcastB a b (-δ)).2 =
      -(batchMatmulBackward broadcastA broadcastB a b δ).2 :=
  (linearOfTranspose _ _ (inner_batchMatmul_right broadcastA broadcastB a b · ·)).map_neg δ

/-- The right component of `batchMatmulBackward` maps the zero cotangent to zero. -/
@[op_deriv_simps] theorem batchMatmulBackward_snd_zero :
    (batchMatmulBackward broadcastA broadcastB a b 0).2 = 0 :=
  (linearOfTranspose _ _ (inner_batchMatmul_right broadcastA broadcastB a b · ·)).map_zero

/-- The left component of the two-dimensional `batchMatmulBackward` maps a sum of cotangents to the
sum of the components. -/
@[op_deriv_simps] theorem batchMatmulBackward_refl_fst_add (a : Tensor ℝ [m, n])
    (b : Tensor ℝ [n, p])
    (δ δ' : Tensor ℝ [m, p]) :
    (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar) (Shape.CanBroadcastTo.refl .scalar) a b
        (δ + δ')).1 =
      (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar)
          (Shape.CanBroadcastTo.refl .scalar) a b
          δ).1 +
        (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar) (Shape.CanBroadcastTo.refl .scalar)
          a b δ').1 :=
  batchMatmulBackward_fst_add (batchA := .scalar) (batchB := .scalar)
      (batch := .scalar) _ _ a b δ δ'

/-- The left component of the two-dimensional `batchMatmulBackward` commutes with multiplying the
cotangent by `k`. -/
@[op_deriv_simps] theorem batchMatmulBackward_refl_fst_smul (a : Tensor ℝ [m, n])
    (b : Tensor ℝ [n, p]) (δ : Tensor ℝ [m, p]) (k : ℝ) :
    (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar) (Shape.CanBroadcastTo.refl .scalar) a b
        (k • δ)).1 =
      k • (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar)
        (Shape.CanBroadcastTo.refl .scalar) a b δ).1 :=
  batchMatmulBackward_fst_smul (batchA := .scalar) (batchB := .scalar)
      (batch := .scalar) _ _ a b δ k

/-- The right component of the two-dimensional `batchMatmulBackward` maps a sum of cotangents to the
sum of the components. -/
@[op_deriv_simps] theorem batchMatmulBackward_refl_snd_add (a : Tensor ℝ [m, n])
    (b : Tensor ℝ [n, p])
    (δ δ' : Tensor ℝ [m, p]) :
    (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar) (Shape.CanBroadcastTo.refl .scalar) a b
        (δ + δ')).2 =
      (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar)
          (Shape.CanBroadcastTo.refl .scalar) a b
          δ).2 +
        (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar) (Shape.CanBroadcastTo.refl .scalar)
          a b δ').2 :=
  batchMatmulBackward_snd_add (batchA := .scalar) (batchB := .scalar)
      (batch := .scalar) _ _ a b δ δ'

/-- The right component of the two-dimensional `batchMatmulBackward` commutes with multiplying the
cotangent by `k`. -/
@[op_deriv_simps] theorem batchMatmulBackward_refl_snd_smul (a : Tensor ℝ [m, n])
    (b : Tensor ℝ [n, p]) (δ : Tensor ℝ [m, p]) (k : ℝ) :
    (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar) (Shape.CanBroadcastTo.refl .scalar) a b
        (k • δ)).2 =
      k • (batchMatmulBackward (Shape.CanBroadcastTo.refl .scalar)
        (Shape.CanBroadcastTo.refl .scalar) a b δ).2 :=
  batchMatmulBackward_snd_smul (batchA := .scalar) (batchB := .scalar)
      (batch := .scalar) _ _ a b δ k

end Linearity

section Contract

variable {s t : Shape} (dims batchDims : List (Fin s.rank × Fin t.rank))
  (h : Shape.ContractValid s t dims batchDims)

/-- Real contraction along `dims` and `batchDims`, as a continuous bilinear map. -/
noncomputable def contractCLM :
    Tensor ℝ s →L[ℝ] Tensor ℝ t →L[ℝ] Tensor ℝ (s.contract t dims batchDims) :=
  clm₂OfTranspose (fun x y => contract x y dims batchDims _ h rfl)
    (fun y g => contractBackwardLeft dims batchDims h g y)
    (fun x g => contractBackwardRight dims batchDims h x g)
    (inner_contract_eq_inner_contractBackwardLeft h)
    (inner_contract_eq_inner_contractBackwardRight h)

/-- `contractCLM dims batchDims h` applied to `x` and `y` is `contract x y dims batchDims`. -/
@[simp] theorem contractCLM_apply (x : Tensor ℝ s) (y : Tensor ℝ t) :
    contractCLM dims batchDims h x y = contract x y dims batchDims _ h rfl :=
  rfl

end Contract

end Tensor

namespace HasPullbackAt

open Tensor

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {x : E}
  {batchA batchB batch : Shape} {m n p : Nat}
  {f : E → Tensor ℝ (batchA ++ [m, n])} {g : E → Tensor ℝ (batchB ++ [n, p])}
  {Df : E →L[ℝ] Tensor ℝ (batchA ++ [m, n])} {Dg : E →L[ℝ] Tensor ℝ (batchB ++ [n, p])}
  {bf : Tensor ℝ (batchA ++ [m, n]) → E} {bg : Tensor ℝ (batchB ++ [n, p]) → E}

/-- The broadcast batched matrix product of two maps, by the product rule, pulled back by the two
components of `batchMatmulBackward` at the operands `f x` and `g x`. -/
@[fun_prop]
theorem batchMatmul (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (hf : HasPullbackAt f Df bf x)
    (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => Tensor.batchMatmul broadcastA broadcastB (f y) (g y))
      (((batchMatmulCLM broadcastA broadcastB).flip (g x)).comp Df +
        (batchMatmulCLM broadcastA broadcastB (f x)).comp Dg)
      (fun δ => bf (batchMatmulBackward broadcastA broadcastB (f x) (g x) δ).1 +
        bg (batchMatmulBackward broadcastA broadcastB (f x) (g x) δ).2) x := by
  simpa only [batchMatmulCLM_apply] using
    bilin (batchMatmulCLM broadcastA broadcastB)
      (fun v δ => (batchMatmulBackward broadcastA broadcastB (f x) v δ).1)
      (fun u δ => (batchMatmulBackward broadcastA broadcastB u (g x) δ).2)
      (fun u v δ => inner_batchMatmul_left broadcastA broadcastB (f x) u v δ)
      (fun u v δ => inner_batchMatmul_right broadcastA broadcastB u (g x) v δ) hf hg

/-- The common-batch matrix product of two maps, by the product rule, pulled back by the products
of the cotangent with the transposed operands `f x` and `g x`. -/
@[fun_prop]
theorem matmulCommonBatch {batch : Shape} {m n p : Nat} {f : E → Tensor ℝ (batch ++ [m, n])}
    {g : E → Tensor ℝ (batch ++ [n, p])} {Df : E →L[ℝ] Tensor ℝ (batch ++ [m, n])}
    {Dg : E →L[ℝ] Tensor ℝ (batch ++ [n, p])} {bf : Tensor ℝ (batch ++ [m, n]) → E}
    {bg : Tensor ℝ (batch ++ [n, p]) → E} (hf : HasPullbackAt f Df bf x)
    (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => Tensor.matmulCommonBatch (f y) (g y))
      ((matmulCommonBatchCLM.flip (g x)).comp Df + (matmulCommonBatchCLM (f x)).comp Dg)
      (fun δ => bf (Tensor.matmulCommonBatch δ
          (permute (g x) (Shape.adjacentSwap (batch ++ [n, p]) batch.rank) (batch ++ [p, n]))) +
        bg (Tensor.matmulCommonBatch
          (permute (f x) (Shape.adjacentSwap (batch ++ [m, n]) batch.rank) (batch ++ [n, m]))
          δ)) x := by
  simpa only [matmulCommonBatchCLM_apply] using
    bilin matmulCommonBatchCLM
      (fun B C => Tensor.matmulCommonBatch C
        (permute B (Shape.adjacentSwap (batch ++ [n, p]) batch.rank) (batch ++ [p, n])))
      (fun A C => Tensor.matmulCommonBatch
        (permute A (Shape.adjacentSwap (batch ++ [m, n]) batch.rank) (batch ++ [n, m])) C)
      inner_matmulCommonBatch_left inner_matmulCommonBatch_right hf hg

/-- Real contraction of two maps, by the product rule, pulled back by `contractBackwardLeft` at
`g x` and `contractBackwardRight` at `f x`. -/
@[fun_prop]
theorem contract {s t : Shape} (dims batchDims : List (Fin s.rank × Fin t.rank))
    (h : Shape.ContractValid s t dims batchDims) {f : E → Tensor ℝ s} {g : E → Tensor ℝ t}
    {Df : E →L[ℝ] Tensor ℝ s} {Dg : E →L[ℝ] Tensor ℝ t} {bf : Tensor ℝ s → E}
    {bg : Tensor ℝ t → E} (hf : HasPullbackAt f Df bf x) (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => Tensor.contract (f y) (g y) dims batchDims _ h rfl)
      (((contractCLM dims batchDims h).flip (g x)).comp Df +
        (contractCLM dims batchDims h (f x)).comp Dg)
      (fun δ => bf (contractBackwardLeft dims batchDims h δ (g x)) +
        bg (contractBackwardRight dims batchDims h (f x) δ)) x := by
  simpa only [contractCLM_apply] using
    bilin (contractCLM dims batchDims h) (fun y g => contractBackwardLeft dims batchDims h g y)
      (fun x g => contractBackwardRight dims batchDims h x g)
      (inner_contract_eq_inner_contractBackwardLeft h)
      (inner_contract_eq_inner_contractBackwardRight h) hf hg

end HasPullbackAt

namespace Attention

open Tensor

/-- Over the reals, a one-group `scaledProducts` is the common-batch matrix product scaled by
`c`. -/
theorem scaledProducts_one_eq_scale {batch : Shape} {m n p : Nat}
    (X : Tensor ℝ (batch ++ [m, n])) (Y : Tensor ℝ (batch ++ [n, p])) (c : ℝ) :
    scaledProducts (fun _ : Fin 1 => X) (fun _ => Y) c =
      Tensor.scale (matmulCommonBatch X Y) c := by
  rw [scaledProducts_eq_scaledProductsFast]
  induction batch with
  | scalar =>
    simp only [scaledProductsFast_scalar, scaledProductsSlice_one
      Numeric.QuotientArithmetic.supported_real, Bool.false_eq_true, ↓reduceIte,
      matmulCommonBatch_scalar]
  | dim k batch ih =>
    simp only [scaledProductsFast_dim, ih, matmulCommonBatch, Tensor.scale, map_stackLeading]

variable {batchA batchB batch : Shape} {m n p : Nat}
  (broadcastA : Shape.CanBroadcastTo batchA batch)
  (broadcastB : Shape.CanBroadcastTo batchB batch)

/-- The first component of `scaledMatmulBackward` is the transpose of `scaledMatmul` in its left
operand: it reads the right operand only, so the left operand `a` it receives is arbitrary. -/
theorem inner_scaledMatmul_left (a u : Tensor ℝ (batchA ++ [m, n]))
    (v : Tensor ℝ (batchB ++ [n, p])) (δ : Tensor ℝ (batch ++ [m, p])) (c : ℝ) :
    ⟪scaledMatmul broadcastA broadcastB u v c, δ⟫ =
      ⟪u, (scaledMatmulBackward broadcastA broadcastB a v δ c).1⟫ := by
  simp only [scaledMatmul, scaledMatmulBackward, scaledProducts_one_eq_scale]
  rw [← inner_broadcast, ← dot_eq_inner, ← dot_eq_inner, dot_scale_left,
    dot_scale_right, dot_eq_inner, dot_eq_inner, inner_matmulCommonBatch_left]

/-- The second component of `scaledMatmulBackward` is the transpose of `scaledMatmul` in its right
operand: it reads the left operand only, so the right operand `b` it receives is arbitrary. -/
theorem inner_scaledMatmul_right (u : Tensor ℝ (batchA ++ [m, n]))
    (b v : Tensor ℝ (batchB ++ [n, p])) (δ : Tensor ℝ (batch ++ [m, p])) (c : ℝ) :
    ⟪scaledMatmul broadcastA broadcastB u v c, δ⟫ =
      ⟪v, (scaledMatmulBackward broadcastA broadcastB u b δ c).2⟫ := by
  simp only [scaledMatmul, scaledMatmulBackward, scaledProducts_one_eq_scale]
  rw [← inner_broadcast, ← dot_eq_inner, ← dot_eq_inner, dot_scale_left,
    dot_scale_right, dot_eq_inner, dot_eq_inner, inner_matmulCommonBatch_right]

/-- The scaled matrix product with a fixed scale `c`, as a continuous bilinear map. -/
noncomputable def scaledMatmulCLM (c : ℝ) :
    Tensor ℝ (batchA ++ [m, n]) →L[ℝ] Tensor ℝ (batchB ++ [n, p]) →L[ℝ]
      Tensor ℝ (batch ++ [m, p]) :=
  clm₂OfTranspose (fun u v => scaledMatmul broadcastA broadcastB u v c)
    (fun v δ => (scaledMatmulBackward broadcastA broadcastB 0 v δ c).1)
    (fun u δ => (scaledMatmulBackward broadcastA broadcastB u 0 δ c).2)
    (fun u v δ => inner_scaledMatmul_left broadcastA broadcastB 0 u v δ c)
    (fun u v δ => inner_scaledMatmul_right broadcastA broadcastB u 0 v δ c)

/-- `scaledMatmulCLM c` applied to `u` and `v` is `scaledMatmul u v c`. -/
@[simp] theorem scaledMatmulCLM_apply (c : ℝ) (u : Tensor ℝ (batchA ++ [m, n]))
    (v : Tensor ℝ (batchB ++ [n, p])) :
    scaledMatmulCLM broadcastA broadcastB c u v = scaledMatmul broadcastA broadcastB u v c :=
  rfl

end Attention

namespace HasPullbackAt

open Tensor

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {x : E}
  {batchA batchB batch : Shape} {m n p : Nat}
  {f : E → Tensor ℝ (batchA ++ [m, n])} {g : E → Tensor ℝ (batchB ++ [n, p])}
  {Df : E →L[ℝ] Tensor ℝ (batchA ++ [m, n])} {Dg : E →L[ℝ] Tensor ℝ (batchB ++ [n, p])}
  {bf : Tensor ℝ (batchA ++ [m, n]) → E} {bg : Tensor ℝ (batchB ++ [n, p]) → E}

/-- The scaled matrix product of two maps with a fixed scale `c`, by the product rule, pulled back
by the two components of `scaledMatmulBackward` at the operands `f x` and `g x`. -/
@[fun_prop]
theorem scaledMatmul (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (c : ℝ) (hf : HasPullbackAt f Df bf x)
    (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => Attention.scaledMatmul broadcastA broadcastB (f y) (g y) c)
      (((Attention.scaledMatmulCLM broadcastA broadcastB c).flip (g x)).comp Df +
        (Attention.scaledMatmulCLM broadcastA broadcastB c (f x)).comp Dg)
      (fun δ => bf (Attention.scaledMatmulBackward broadcastA broadcastB (f x) (g x) δ c).1 +
        bg (Attention.scaledMatmulBackward broadcastA broadcastB (f x) (g x) δ c).2) x := by
  simpa only [Attention.scaledMatmulCLM_apply] using
    bilin (Attention.scaledMatmulCLM broadcastA broadcastB c)
      (fun v δ => (Attention.scaledMatmulBackward broadcastA broadcastB (f x) v δ c).1)
      (fun u δ => (Attention.scaledMatmulBackward broadcastA broadcastB u (g x) δ c).2)
      (fun u v δ => Attention.inner_scaledMatmul_left broadcastA broadcastB (f x) u v δ c)
      (fun u v δ => Attention.inner_scaledMatmul_right broadcastA broadcastB u (g x) v δ c) hf hg

end HasPullbackAt

namespace Tensor

/-- Mapping `f` over the leading shape `L` is transposed by mapping a transpose `g` of `f` over
`L`. -/
theorem inner_mapLeading {s t : Shape} (L : Shape) {f : Tensor ℝ s → Tensor ℝ t}
    {g : Tensor ℝ t → Tensor ℝ s} (h : ∀ u δ, ⟪f u, δ⟫ = ⟪u, g δ⟫) (x : Tensor ℝ (L ++ s))
    (δ : Tensor ℝ (L ++ t)) : ⟪mapLeading L f x, δ⟫ = ⟪x, mapLeading L g δ⟫ := by
  induction L with
  | scalar => exact h x δ
  | dim k L ih =>
    refine (inner_eq_sum_unstack _ _).trans ((Finset.sum_congr rfl fun i _ => ?_).trans
      (inner_eq_sum_unstack _ _).symm)
    simp only [mapLeading_dim, unstack_stackLeading]
    exact ih (x.unstack i) (δ.unstack i)

end Tensor

namespace Linear

open Tensor

variable {inDim outDim : Nat}

/-- `backwardInput W` is the transpose of the matrix-vector product with `W` in the vector. -/
theorem inner_matvec_backwardInput (W : Tensor ℝ [outDim, inDim]) (v : Tensor ℝ [inDim])
    (δ : Tensor ℝ [outDim]) :
    ⟪contract W v _ _ [outDim] .matvec, δ⟫ = ⟪v, backwardInput W δ⟫ := by
  rw [← dot_eq_inner, ← dot_eq_inner, dot_comm, dot_contract_matvec, dot_comm,
    backwardInput]

/-- `batchBackwardWeight [] v`, the outer product with `v`, is the transpose of the matrix-vector
product with `v` in the matrix. -/
theorem inner_matvec_batchBackwardWeight (W : Tensor ℝ [outDim, inDim]) (v : Tensor ℝ [inDim])
    (δ : Tensor ℝ [outDim]) :
    ⟪contract W v _ _ [outDim] .matvec, δ⟫ = ⟪W, batchBackwardWeight [] v δ⟫ := by
  rw [← dot_eq_inner, ← dot_eq_inner, dot_vector_eq_sum, dot_mat_eq_sum]
  simp only [getScalar_contract_matvec_eq_sum, batchBackwardWeight_scalar_apply, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- The matrix-vector product, as a continuous bilinear map in the matrix and the vector. -/
noncomputable def matvecCLM :
    Tensor ℝ [outDim, inDim] →L[ℝ] Tensor ℝ [inDim] →L[ℝ] Tensor ℝ [outDim] :=
  clm₂OfTranspose (fun W v => contract W v _ _ [outDim] .matvec)
    (fun v δ => batchBackwardWeight [] v δ) (fun W δ => backwardInput W δ)
    inner_matvec_batchBackwardWeight inner_matvec_backwardInput

/-- `matvecCLM` applied to `W` and `v` is the matrix-vector product of `W` and `v`. -/
@[simp] theorem matvecCLM_apply (W : Tensor ℝ [outDim, inDim]) (v : Tensor ℝ [inDim]) :
    matvecCLM W v = contract W v _ _ [outDim] .matvec :=
  rfl

/-- Applying `backwardInput W` to every row of `D` is the matrix product of `D` and `W`. -/
theorem mapLeading_backwardInput {n : Nat} (W : Tensor ℝ [outDim, inDim])
    (D : Tensor ℝ [n, outDim]) : mapLeading [n] (backwardInput W) D = matmul D W := by
  refine ext_get2 fun k j => ?_
  rw [get2_matmul_eq_sum, get2_eq_getScalar_unstack, unstack_mapLeading, backwardInput,
    getScalar_contract_vecmat_eq_sum]
  simp only [get2_eq_getScalar_unstack]

/-- Over a leading shape `L`, `batchBackwardInput L W` is the transpose of the matrix-vector
product with `W` at every leading index, in the input. -/
theorem inner_mapLeading_batchBackwardInput (L : Shape) (W : Tensor ℝ [outDim, inDim])
    (x : Tensor ℝ (L ++ [inDim])) (δ : Tensor ℝ (L ++ [outDim])) :
    ⟪mapLeading L (fun v => contract W v _ _ [outDim] .matvec) x, δ⟫ =
      ⟪x, batchBackwardInput L W δ⟫ :=
  inner_mapLeading L (inner_matvec_backwardInput W) x δ

/-- Over a leading shape `L`, `batchBackwardWeight L x` is the transpose of the matrix-vector
product with the input `x` at every leading index, in the matrix. -/
theorem inner_mapLeading_batchBackwardWeight (L : Shape) (W : Tensor ℝ [outDim, inDim])
    (x : Tensor ℝ (L ++ [inDim])) (δ : Tensor ℝ (L ++ [outDim])) :
    ⟪mapLeading L (fun v => contract W v _ _ [outDim] .matvec) x, δ⟫ =
      ⟪W, batchBackwardWeight L x δ⟫ := by
  cases L with
  | scalar => exact inner_matvec_batchBackwardWeight W x δ
  | dim n rest =>
    have hx : (Shape.dim n rest ++ [inDim]).size = Shape.size [(Shape.dim n rest).size, inDim] := by
      simp [Shape.size_append, Nat.mul_assoc]
    have hδ : (Shape.dim n rest ++ [outDim]).size =
        Shape.size [(Shape.dim n rest).size, outDim] := by
      simp [Shape.size_append, Nat.mul_assoc]
    rw [inner_mapLeading_batchBackwardInput, batchBackwardInput,
      mapLeading_eq_reshape (.dim n rest) _ δ hδ hx.symm, mapLeading_backwardInput,
      real_inner_comm, inner_reshape, ← dot_eq_inner, ← dot_eq_inner, dot_matmul_left_adjoint]
    rfl

/-- Over a leading shape `L`, `batchBackwardBias L` is the transpose of mapping the constant
function with value `b` over `L`, as a function of `b`. -/
theorem inner_mapLeading_const_batchBackwardBias (L : Shape) {s : Shape} (z : Tensor ℝ (L ++ s))
    (b : Tensor ℝ [outDim]) (δ : Tensor ℝ (L ++ [outDim])) :
    ⟪mapLeading L (fun _ => b) z, δ⟫ = ⟪b, batchBackwardBias L δ⟫ := by
  cases L with
  | scalar => rfl
  | dim n rest =>
    have hz : (Shape.dim n rest ++ s).size = Shape.size ((Shape.dim n rest).size :: s) := by
      simp [Shape.size_append, Nat.mul_assoc]
    have hδ : (Shape.dim n rest ++ [outDim]).size =
        Shape.size [(Shape.dim n rest).size, outDim] := by
      simp [Shape.size_append, Nat.mul_assoc]
    rw [mapLeading_eq_reshape (.dim n rest) _ z hz hδ.symm, inner_reshape, inner_eq_sum_unstack]
    simp only [unstack_mapLeading, batchBackwardBias]
    erw [castShape_reduce_sum_zero]
    simp only [inner_eq_sum, Tensor.get_ofCoordFn, sum_eq_coord_sum, Tensor.unstack_apply,
      Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun c _ => ?_
    show _ = ∑ i : Fin (Shape.dim n rest).size × PUnit, _
    rw [Fintype.sum_prod_type]
    simp only [ofFn_apply, Finset.univ_unique, Finset.sum_singleton]
    rfl

/-- The matrix-vector product with one matrix at every index of the leading shape `L`, as a
continuous bilinear map in the matrix and the input. -/
noncomputable def batchMatvecCLM (L : Shape) :
    Tensor ℝ [outDim, inDim] →L[ℝ] Tensor ℝ (L ++ [inDim]) →L[ℝ] Tensor ℝ (L ++ [outDim]) :=
  clm₂OfTranspose (fun W x => mapLeading L (fun v => contract W v _ _ [outDim] .matvec) x)
    (fun x δ => batchBackwardWeight L x δ) (fun W δ => batchBackwardInput L W δ)
    (inner_mapLeading_batchBackwardWeight L) (inner_mapLeading_batchBackwardInput L)

/-- `batchMatvecCLM L` applied to `W` and `x` is the matrix-vector product with `W` at every
leading index of `x`. -/
@[simp] theorem batchMatvecCLM_apply (L : Shape) (W : Tensor ℝ [outDim, inDim])
    (x : Tensor ℝ (L ++ [inDim])) :
    batchMatvecCLM L W x = mapLeading L (fun v => contract W v _ _ [outDim] .matvec) x :=
  rfl

/-- The bias repeated at every index of the leading shape `L`, as a continuous linear map. -/
noncomputable def batchBiasCLM (L : Shape) :
    Tensor ℝ [outDim] →L[ℝ] Tensor ℝ (L ++ [outDim]) :=
  clmOfTranspose (fun b => mapLeading L (fun _ : Tensor ℝ [] => b) 0) (batchBackwardBias L)
    (inner_mapLeading_const_batchBackwardBias L 0)

/-- `batchBiasCLM L` applied to `b` is the constant function with value `b` mapped over the
leading shape `L` of the zero tensor. -/
@[simp] theorem batchBiasCLM_apply (L : Shape) (b : Tensor ℝ [outDim]) :
    batchBiasCLM L b = mapLeading L (fun _ : Tensor ℝ [] => b) 0 :=
  rfl

/-- The linear layer is the matrix-vector product with the weights plus the bias. -/
theorem forward_eq (W : Tensor ℝ [outDim, inDim]) (b : Tensor ℝ [outDim])
    (v : Tensor ℝ [inDim]) : forward { weight := W, bias := b } v = matvecCLM W v + b := by
  apply Tensor.ext
  intro c
  simp only [forward, matvecCLM_apply, Tensor.add_apply]

/-- Over a leading shape `L`, the linear layer is the matrix-vector product with the weights at
every leading index plus the bias repeated at every leading index. -/
theorem batchForward_eq (L : Shape) (W : Tensor ℝ [outDim, inDim]) (b : Tensor ℝ [outDim])
    (x : Tensor ℝ (L ++ [inDim])) :
    batchForward L { weight := W, bias := b } x =
      batchMatvecCLM L W x + batchBiasCLM L b := by
  apply Tensor.ext
  intro c
  simp only [batchForward, forward, batchMatvecCLM_apply, batchBiasCLM_apply,
    mapLeading_apply, Tensor.add_apply]

section Cotangent

variable (W : Tensor ℝ [outDim, inDim]) (v : Tensor ℝ [inDim]) (δ δ' : Tensor ℝ [outDim]) (k : ℝ)

/-- `backwardInput W` maps a sum of cotangents to the sum of the input gradients. -/
@[op_deriv_simps] theorem backwardInput_add :
    backwardInput W (δ + δ') = backwardInput W δ + backwardInput W δ' :=
  (linearOfTranspose _ _ (inner_matvec_backwardInput W)).map_add δ δ'

/-- `backwardInput W` commutes with multiplying the cotangent by `k`. -/
@[op_deriv_simps] theorem backwardInput_smul : backwardInput W (k • δ) = k • backwardInput W δ :=
  (linearOfTranspose _ _ (inner_matvec_backwardInput W)).map_smul k δ

/-- `backwardInput W` maps a negated cotangent to the negated input gradient. -/
@[op_deriv_simps] theorem backwardInput_neg : backwardInput W (-δ) = -backwardInput W δ :=
  (linearOfTranspose _ _ (inner_matvec_backwardInput W)).map_neg δ

/-- `backwardInput W` maps the zero cotangent to zero. -/
@[op_deriv_simps] theorem backwardInput_zero : backwardInput W (0 : Tensor ℝ [outDim]) = 0 :=
  (linearOfTranspose _ _ (inner_matvec_backwardInput W)).map_zero

variable (L : Shape) (x : Tensor ℝ (L ++ [inDim])) (g g' : Tensor ℝ (L ++ [outDim]))

/-- `batchBackwardWeight L x` maps a sum of cotangents to the sum of the weight gradients. -/
@[op_deriv_simps] theorem batchBackwardWeight_add :
    batchBackwardWeight L x (g + g') = batchBackwardWeight L x g + batchBackwardWeight L x g' :=
  (linearOfTranspose _ _ (inner_mapLeading_batchBackwardWeight L · x)).map_add g g'

/-- `batchBackwardWeight L x` commutes with multiplying the cotangent by `k`. -/
@[op_deriv_simps] theorem batchBackwardWeight_smul :
    batchBackwardWeight L x (k • g) = k • batchBackwardWeight L x g :=
  (linearOfTranspose _ _ (inner_mapLeading_batchBackwardWeight L · x)).map_smul k g

/-- `batchBackwardWeight L x` maps a negated cotangent to the negated weight gradient. -/
@[op_deriv_simps] theorem batchBackwardWeight_neg :
    batchBackwardWeight L x (-g) = -batchBackwardWeight L x g :=
  (linearOfTranspose _ _ (inner_mapLeading_batchBackwardWeight L · x)).map_neg g

/-- `batchBackwardWeight L x` maps the zero cotangent to zero. -/
@[op_deriv_simps] theorem batchBackwardWeight_zero :
    batchBackwardWeight L x (0 : Tensor ℝ (L ++ [outDim])) = 0 :=
  (linearOfTranspose _ _ (inner_mapLeading_batchBackwardWeight L · x)).map_zero

end Cotangent

end Linear

namespace HasPullbackAt

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {x : E} {inDim outDim : Nat}
  {fW : E → Tensor ℝ [outDim, inDim]} {fb : E → Tensor ℝ [outDim]}
  {DW : E →L[ℝ] Tensor ℝ [outDim, inDim]} {Db : E →L[ℝ] Tensor ℝ [outDim]}
  {bW : Tensor ℝ [outDim, inDim] → E} {bb : Tensor ℝ [outDim] → E}

/-- The linear layer applied to maps for its weights, bias and input, by the product rule, pulled
back by the outer product `Linear.batchBackwardWeight []` with the input `fx x`, by
`Linear.backwardInput` at the weights `fW x` and by the identity on the bias. -/
@[fun_prop]
theorem linearForward {fx : E → Tensor ℝ [inDim]} {Dx : E →L[ℝ] Tensor ℝ [inDim]}
    {bx : Tensor ℝ [inDim] → E} (hW : HasPullbackAt fW DW bW x) (hb : HasPullbackAt fb Db bb x)
    (hx : HasPullbackAt fx Dx bx x) :
    HasPullbackAt (fun y => Linear.forward { weight := fW y, bias := fb y } (fx y))
      ((Linear.matvecCLM.flip (fx x)).comp DW + (Linear.matvecCLM (fW x)).comp Dx + Db)
      (fun δ => bW (Linear.batchBackwardWeight [] (fx x) δ) + bx (Linear.backwardInput (fW x) δ) +
        bb δ) x :=
  ((bilin Linear.matvecCLM (fun v δ => Linear.batchBackwardWeight [] v δ)
    (fun W δ => Linear.backwardInput W δ) Linear.inner_matvec_batchBackwardWeight
    Linear.inner_matvec_backwardInput hW hx).add hb).congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun y => Linear.forward_eq (fW y) (fb y) (fx y))

/-- The linear layer over a leading shape `L` applied to maps for its weights, bias and input, by
the product rule, pulled back by `Linear.batchBackwardWeight` at the input `fx x`, by
`Linear.batchBackwardInput` at the weights `fW x` and by `Linear.batchBackwardBias` on the bias. -/
@[fun_prop]
theorem linearBatchForward (L : Shape) {fx : E → Tensor ℝ (L ++ [inDim])}
    {Dx : E →L[ℝ] Tensor ℝ (L ++ [inDim])} {bx : Tensor ℝ (L ++ [inDim]) → E}
    (hW : HasPullbackAt fW DW bW x) (hb : HasPullbackAt fb Db bb x)
    (hx : HasPullbackAt fx Dx bx x) :
    HasPullbackAt (fun y => Linear.batchForward L { weight := fW y, bias := fb y } (fx y))
      (((Linear.batchMatvecCLM L).flip (fx x)).comp DW +
        (Linear.batchMatvecCLM L (fW x)).comp Dx + (Linear.batchBiasCLM L).comp Db)
      (fun δ => bW (Linear.batchBackwardWeight L (fx x) δ) +
        bx (Linear.batchBackwardInput L (fW x) δ) + bb (Linear.batchBackwardBias L δ)) x :=
  ((bilin (Linear.batchMatvecCLM L) (fun v δ => Linear.batchBackwardWeight L v δ)
    (fun W δ => Linear.batchBackwardInput L W δ) (Linear.inner_mapLeading_batchBackwardWeight L)
    (Linear.inner_mapLeading_batchBackwardInput L) hW hx).add
    (clm (Linear.batchBiasCLM L) (Linear.batchBackwardBias L)
      (Linear.inner_mapLeading_const_batchBackwardBias L 0) hb)).congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun y => Linear.batchForward_eq L (fW y) (fb y) (fx y))

end HasPullbackAt

namespace Op

/-- The forward map of `Op.matmul` is differentiable in both operands jointly, and its stored
pullback is the adjoint of that derivative, for vector or matrix operands, broadcast batch
prefixes and every order that covers the inner dimension. -/
@[op_cert TorchLean.Op.matmul derivative 0 1]
theorem matmul_prod_backward_eq_adjoint {batchA batchB batch : Shape} {m n p : Nat}
    (lv rv : Bool) (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (order : Tensor.ReduceOrder)
    (hcov : order.Covers n) (a : Tensor ℝ (Shape.matmulLeft lv batchA m n))
    (b : Tensor ℝ (Shape.matmulRight rv batchB n p))
    (δ : Tensor ℝ (Shape.matmulOut lv rv batch m p)) :
    DifferentiableAt ℝ (fun q : WithLp 2 (Tensor ℝ (Shape.matmulLeft lv batchA m n) ×
          Tensor ℝ (Shape.matmulRight rv batchB n p)) =>
        (((Op.matmul lv rv hl hr broadcastA broadcastB order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward
          (q.fst, q.snd, ())).1)
      (WithLp.toLp 2 (a, b)) ∧
    WithLp.toLp 2
        ((((Op.matmul lv rv hl hr broadcastA broadcastB order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).backward
          (a, b, ()) (δ, ())).1,
        (((Op.matmul lv rv hl hr broadcastA broadcastB order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).backward
          (a, b, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun q : WithLp 2 (Tensor ℝ (Shape.matmulLeft lv batchA m n) ×
          Tensor ℝ (Shape.matmulRight rv batchB n p)) =>
        (((Op.matmul lv rv hl hr broadcastA broadcastB order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward
          (q.fst, q.snd, ())).1)
        (WithLp.toLp 2 (a, b))).adjoint δ := by
  op_deriv [Tensor.batchMatmul_eq_leftFold _ _ _ _ hcov]

/-- The forward map of `Op.scaledMatmul` with a frozen scale `s` is differentiable in both operands
jointly, and its stored pullback is the adjoint of that derivative, for vector or matrix operands,
broadcast batch prefixes and every order that covers the inner dimension. -/
@[op_cert TorchLean.Op.scaledMatmul derivative 0 1]
theorem scaledMatmul_prod_backward_eq_adjoint {batchA batchB batch : Shape} {m n p : Nat}
    (lv rv : Bool) (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (order : Tensor.ReduceOrder)
    (hcov : order.Covers n) (a : Tensor ℝ (Shape.matmulLeft lv batchA m n))
    (b : Tensor ℝ (Shape.matmulRight rv batchB n p))
    (s : Tensor ℝ []) (δ : Tensor ℝ (Shape.matmulOut lv rv batch m p)) :
    DifferentiableAt ℝ (fun q : WithLp 2 (Tensor ℝ (Shape.matmulLeft lv batchA m n) ×
          Tensor ℝ (Shape.matmulRight rv batchB n p)) =>
        (((Op.scaledMatmul lv rv hl hr broadcastA broadcastB order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward
          (q.fst, q.snd, s, ())).1)
      (WithLp.toLp 2 (a, b)) ∧
    WithLp.toLp 2
        ((((Op.scaledMatmul lv rv hl hr broadcastA broadcastB order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).backward
          (a, b, s, ()) (δ, ())).1,
        (((Op.scaledMatmul lv rv hl hr broadcastA broadcastB order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).backward
          (a, b, s, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun q : WithLp 2 (Tensor ℝ (Shape.matmulLeft lv batchA m n) ×
          Tensor ℝ (Shape.matmulRight rv batchB n p)) =>
        (((Op.scaledMatmul lv rv hl hr broadcastA broadcastB order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward
          (q.fst, q.snd, s, ())).1)
        (WithLp.toLp 2 (a, b))).adjoint δ := by
  op_deriv [Attention.scaledMatmul_eq_leftFold_real _ _ _ _ _ hcov]

/-- The forward map of `Op.linear` is differentiable in the weights, the bias and the input
jointly, and its stored pullback is the adjoint of that derivative, at every leading shape
`lead`. -/
@[op_cert TorchLean.Op.linear derivative 0 1 2]
theorem linear_prod_backward_eq_adjoint {lead : Shape} {inDim outDim : Nat}
    (W : Tensor ℝ [outDim, inDim]) (b : Tensor ℝ [outDim]) (x : Tensor ℝ (lead ++ [inDim]))
    (δ : Tensor ℝ (lead ++ [outDim])) :
    DifferentiableAt ℝ (fun q : WithLp 2 (Tensor ℝ [outDim, inDim] ×
          WithLp 2 (Tensor ℝ [outDim] × Tensor ℝ (lead ++ [inDim]))) =>
        (((Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)).rule? (α := ℝ) |>.get
          rule?_linear_isSome).forward (q.fst, q.snd.fst, q.snd.snd, ())).1)
      (WithLp.toLp 2 (W, WithLp.toLp 2 (b, x))) ∧
    WithLp.toLp 2
        ((((Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)).rule? (α := ℝ) |>.get
          rule?_linear_isSome).backward (W, b, x, ()) (δ, ())).1,
        WithLp.toLp 2
          ((((Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)).rule? (α := ℝ) |>.get
            rule?_linear_isSome).backward (W, b, x, ()) (δ, ())).2.1,
          (((Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)).rule? (α := ℝ) |>.get
            rule?_linear_isSome).backward (W, b, x, ()) (δ, ())).2.2.1)) =
      (fderiv ℝ (fun q : WithLp 2 (Tensor ℝ [outDim, inDim] ×
          WithLp 2 (Tensor ℝ [outDim] × Tensor ℝ (lead ++ [inDim]))) =>
        (((Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)).rule? (α := ℝ) |>.get
          rule?_linear_isSome).forward (q.fst, q.snd.fst, q.snd.snd, ())).1)
        (WithLp.toLp 2 (W, WithLp.toLp 2 (b, x)))).adjoint δ := by
  simp only [Op.rule?_linear, Option.get_some]
  apply HasPullbackAt.derivCert
  · fun_prop
  · refine withLp_prod_ext ?_ (withLp_prod_ext ?_ ?_) <;> simp

/-- The forward-mode rule of `linear` is adjoint to its three pullbacks, at every leading shape
and every real input. -/
@[op_cert TorchLean.Op.linear algebraic]
theorem linear_jvp_adjoint {lead : Shape} {inDim outDim : Nat}
    (W dW : Tensor ℝ [outDim, inDim]) (b db : Tensor ℝ [outDim])
    (x dx : Tensor ℝ (lead ++ [inDim])) (δ : Tensor ℝ (lead ++ [outDim])) :
    let rule := (Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)).rule? (α := ℝ)
      |>.get rule?_linear_isSome
    Tensor.dotProduct ((rule.jvp?.get rfl) (W, b, x, ()) (dW, db, dx, ())).1 δ =
      Tensor.dotProduct dW (rule.backward (W, b, x, ()) (δ, ())).1 +
        Tensor.dotProduct db (rule.backward (W, b, x, ()) (δ, ())).2.1 +
        Tensor.dotProduct dx (rule.backward (W, b, x, ()) (δ, ())).2.2.1 := by
  intro rule
  have h0 : Tensor.full [outDim] (0 : ℝ) = 0 := rfl
  show Tensor.dotProduct (Linear.batchForward lead { weight := dW, bias := db } x +
      Linear.batchForward lead { weight := W, bias := Tensor.full _ 0 } dx) δ =
    Tensor.dotProduct dW (Linear.batchBackwardWeight lead x δ) +
      Tensor.dotProduct db (Linear.batchBackwardBias lead δ) +
      Tensor.dotProduct dx (Linear.batchBackwardInput lead W δ)
  simp only [Tensor.dot_eq_inner, Linear.batchForward_eq, h0, map_zero, add_zero,
    inner_add_left, Linear.batchMatvecCLM_apply, Linear.batchBiasCLM_apply]
  rw [Linear.inner_mapLeading_batchBackwardWeight _ dW x δ,
    Linear.inner_mapLeading_batchBackwardInput _ W dx δ,
    Linear.inner_mapLeading_const_batchBackwardBias _ 0 db δ]

/-- The forward map of `Op.contract` is differentiable in both operands jointly, and its stored
pullback is the adjoint of that derivative, in every order that covers the contracted
coordinates. -/
@[op_cert TorchLean.Op.contract derivative 0 1]
theorem contract_prod_backward_eq_adjoint {s t : Shape}
    (dims batchDims : List (Fin s.rank × Fin t.rank))
    (h : Shape.ContractValid s t dims batchDims) (order : Tensor.ReduceOrder)
    (hcov : order.Covers (Shape.size ((dims.map Prod.fst).map s.extent))) (x : Tensor ℝ s)
    (y : Tensor ℝ t)
    (δ : Tensor ℝ (s.contract t dims batchDims)) :
    DifferentiableAt ℝ (fun q : WithLp 2 (Tensor ℝ s × Tensor ℝ t) =>
        (((Op.contract dims batchDims h order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward
          (q.fst, q.snd, ())).1) (WithLp.toLp 2 (x, y)) ∧
    WithLp.toLp 2
        ((((Op.contract dims batchDims h order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).backward
          (x, y, ()) (δ, ())).1,
        (((Op.contract dims batchDims h order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).backward
          (x, y, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun q : WithLp 2 (Tensor ℝ s × Tensor ℝ t) =>
        (((Op.contract dims batchDims h order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward
          (q.fst, q.snd, ())).1) (WithLp.toLp 2 (x, y))).adjoint δ := by
  op_deriv [Tensor.contract_eq_leftFold _ _ dims batchDims _ h _ hcov]

end Op

end TorchLean
