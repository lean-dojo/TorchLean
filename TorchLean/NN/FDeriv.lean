/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Analysis.InnerProductSpace.Adjoint
public import TorchLean.NN.Tape.AdjointOp
public import TorchLean.Tensor.Algebra.Real
public import TorchLean.Tensor.Elementwise.Real
public import TorchLean.Tensor.LinearAlgebra.Norm
public import TorchLean.NN.Vec
public import TorchLean.NN.Gradients.Activation
public import TorchLean.Tensor.Contract

/-!
# FDeriv Core

Fréchet-derivative (`HasFDerivAt`) statements for the adjoint-certified autograd layer. A bridge
from the pairing `dot` to the Euclidean inner product and coordinatewise calculus on Euclidean
vectors (`elemwise`, `elemwiseDerivCLM`) lead up to a theorem for a 2-layer MLP
(Linear → ReLU → Linear).
After translating between tensors and vectors, the reverse-mode `backward` of
`(Tape.AdjointOp.mlp l1 l2).op` is the adjoint derivative of `Vec.mlp l1 l2`, so
`backward x δ = (fderiv ℝ (Vec.mlp l1 l2) x).adjoint δ`. The theorem is about `backward` only:
`Vec.mlp` is defined on vectors, separately from the composed forward, and
`Vec.mlp_vectorToVec` in `TorchLean.NN.FDeriv.MLP` identifies it with `MLP.forward`.

Everything here is over `ℝ`, the exact arithmetic of the specs. ReLU is not differentiable at 0,
so the ReLU and MLP theorems assume that no pre-activation coordinate is zero. For
`f : ℝⁿ → ℝᵐ`, reverse mode computes `δ ↦ (Df(x))ᵗ δ`, and a scalar loss is the case `m = 1`
with `δ = 1`.

## PyTorch correspondence
- PyTorch's backward computes reverse-mode VJPs, which are Jacobian-transpose products.
  https://pytorch.org/docs/stable/autograd.html
- The linear layers and ReLU in the example are standard PyTorch building blocks.
  https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
  https://pytorch.org/docs/stable/generated/torch.nn.functional.relu.html
-/

@[expose] public section

namespace TorchLean

open Tensor
open scoped BigOperators

noncomputable section

open Vec

/-!
## Dot-product vs. Euclidean inner product

To connect `Tape.AdjointOp` (stated with the tensor pairing) to `fderiv` and adjoints
(stated with Euclidean inner products), we prove that the pairing `dot` agrees with `inner` after
vectorization.
-/

/-- Applying `EuclideanSpace.equiv` to the Euclidean view of a rank-one tensor returns the
tensor's coordinates. -/
@[simp] theorem Tensor.equiv_vectorToVec {n : Nat} (t : Tensor ℝ [n]) :
    EuclideanSpace.equiv (Fin n) ℝ (vectorToVec t) = Tensor.getScalar t :=
  funext (vectorToVec_ofLp t)

/-- Vectorization commutes with tensor addition. -/
theorem Tensor.vectorToVec_add {n : Nat} (a b : Tensor ℝ [n]) :
    vectorToVec (a + b) = vectorToVec a + vectorToVec b := by
  ext i
  simp [vectorToVec_ofLp, getScalar_add]

/--
Vectorization commutes with elementwise mapping: `vectorToVec (Tensor.map f t)` applies `f` to
each coordinate of `TorchLean.Tensor.getScalar t`.
-/
theorem Tensor.vectorToVec_map {n : Nat} (f : ℝ → ℝ) (t : Tensor ℝ [n]) :
    vectorToVec (Tensor.map (shape := .dim n .scalar) f t) =
      (EuclideanSpace.equiv (Fin n) ℝ).symm fun i => f (Tensor.getScalar t i) := by
  ext i
  simp [vectorToVec_ofLp]

-- ---------------------------------------------------------------------------
-- Linear layer on Euclidean vectors
-- ---------------------------------------------------------------------------

/--
Vectorization commutes with matrix–vector multiplication: `Tensor.vectorToVec` of
`Tensor.contract A v _ _ [m] .matvec` is `Matrix.toEuclideanLin (Tensor.matrixEquiv ℝ m n A)`
applied to `Tensor.vectorToVec v`.
-/
theorem Tensor.vectorToVec_contract_matvec {m n : Nat}
    (A : Tensor ℝ [m, n]) (v : Tensor ℝ [n]) :
    vectorToVec (Tensor.contract A v _ _ [m] .matvec) =
      (Matrix.toEuclideanLin (Tensor.matrixEquiv ℝ m n A)).toContinuousLinearMap
        (vectorToVec v) := by
  classical
  apply (EuclideanSpace.equiv (Fin m) ℝ).injective
  funext i
  -- Both sides are equal as `Fin m → ℝ`. Match them via the coordinate sum.
  simpa [Tensor.matrixEquiv_apply, get2_eq_apply, Matrix.mulVec, dotProduct,
    Tensor.equiv_vectorToVec] using
    (getScalar_contract_matvec_eq_sum (A := A) (v := v) (i := i))

/--
Affine map `x ↦ W x + b` on Euclidean vectors, the vector-space analogue of `Linear.forward`.
-/
def Vec.affine {inDim outDim : Nat}
    (W : Matrix (Fin outDim) (Fin inDim) ℝ) (b : Vec outDim) :
    Vec inDim → Vec outDim :=
  fun x => (Matrix.toEuclideanLin W).toContinuousLinearMap x + b

/-- `Vec.affine W b` has Fréchet derivative `(Matrix.toEuclideanLin W).toContinuousLinearMap` at
every point, because it is a continuous linear map plus a constant. -/
theorem Vec.hasFDerivAt_affine {inDim outDim : Nat}
    (W : Matrix (Fin outDim) (Fin inDim) ℝ) (b : Vec outDim) (x : Vec inDim) :
    HasFDerivAt (affine (inDim := inDim) (outDim := outDim) W b)
      (Matrix.toEuclideanLin W).toContinuousLinearMap x := by
  have hlin :
      HasFDerivAt (fun x : Vec inDim => (Matrix.toEuclideanLin W).toContinuousLinearMap x)
        (Matrix.toEuclideanLin W).toContinuousLinearMap x :=
    ContinuousLinearMap.hasFDerivAt (Matrix.toEuclideanLin W).toContinuousLinearMap
  change HasFDerivAt
    (fun x : Vec inDim => (Matrix.toEuclideanLin W).toContinuousLinearMap x + b)
    (Matrix.toEuclideanLin W).toContinuousLinearMap x
  simpa using hlin.add_const b

/--
Vectorization of `forward` is the Euclidean affine map built from the same weights/bias.
-/
theorem Linear.vectorToVec_forward {inDim outDim : Nat}
    (l : Linear ℝ inDim outDim) (x : Tensor ℝ [inDim]) :
    vectorToVec (forward (α := ℝ) l x)
      =
    affine (inDim := inDim) (outDim := outDim)
      (Tensor.matrixEquiv ℝ outDim inDim l.weight) (vectorToVec l.bias) (vectorToVec x) := by
  classical
  simp [forward, affine, vectorToVec_add, vectorToVec_contract_matvec]

-- ---------------------------------------------------------------------------
-- Generic coordinatewise calculus (`Vec n → Vec n`)
-- ---------------------------------------------------------------------------

/--
Apply a scalar function `f : ℝ → ℝ` to each coordinate of a Euclidean vector, as `Tensor.map`
does for tensors.
-/
def Vec.elemwise {n : Nat} (f : ℝ → ℝ) : Vec n → Vec n :=
  fun x => WithLp.toLp 2 fun i : Fin n => f (x.ofLp i)

/--
The derivative candidate for `elemwise f` at a point `x`, built from a proposed scalar
derivative `f'`.

Concretely: `(elemwiseDerivCLM f' x) dx` has coordinates `i ↦ f'(xᵢ) * dxᵢ`.
-/
def Vec.elemwiseDerivCLM {n : Nat} (f' : ℝ → ℝ) (x : Vec n) : Vec n →L[ℝ] Vec n :=
  (EuclideanSpace.equiv (Fin n) ℝ).symm.toContinuousLinearMap.comp <|
    ContinuousLinearMap.pi (fun i : Fin n =>
      ContinuousLinearMap.smulRight (M₁ := Vec n) (M₂ := ℝ) (R := ℝ) (S := ℝ)
        (EuclideanSpace.proj (𝕜 := ℝ) i) (f' (x.ofLp i)))

/--
If `f` has derivative `f' (x i)` at every coordinate `x i`, then `elemwise f` has the diagonal
Fréchet derivative `elemwiseDerivCLM f' x` at `x`.

Maps such as ReLU, whose scalar derivative fails to exist at finitely many points, need this
pointwise form.
-/
theorem Vec.hasFDerivAt_elemwise {n : Nat} {f f' : ℝ → ℝ} (x : Vec n)
    (hf : ∀ i : Fin n, HasDerivAt f (f' (x.ofLp i)) (x.ofLp i)) :
    HasFDerivAt (elemwise (n := n) f) (elemwiseDerivCLM (n := n) f' x) x := by
  classical
  have hcoord :
      ∀ i : Fin n,
        HasFDerivAt (fun x : Vec n => f (x.ofLp i))
          (ContinuousLinearMap.smulRight (M₁ := Vec n) (M₂ := ℝ) (R := ℝ) (S := ℝ)
            (EuclideanSpace.proj (𝕜 := ℝ) i) (f' (x.ofLp i))) x := by
    intro i
    have hfF :
        HasFDerivAt f
          (ContinuousLinearMap.smulRight (M₁ := ℝ) (M₂ := ℝ) (R := ℝ) (S := ℝ)
            (1 : ℝ →L[ℝ] ℝ) (f' (x.ofLp i))) (x.ofLp i) :=
      (hf i).hasFDerivAt
    have happly : HasFDerivAt (fun x : Vec n => x.ofLp i) (EuclideanSpace.proj (𝕜 := ℝ) i) x :=
      (EuclideanSpace.proj (𝕜 := ℝ) i).hasFDerivAt
    have hlin :
        (ContinuousLinearMap.smulRight (M₁ := ℝ) (M₂ := ℝ) (R := ℝ) (S := ℝ)
            (1 : ℝ →L[ℝ] ℝ) (f' (x.ofLp i))).comp (EuclideanSpace.proj (𝕜 := ℝ) i)
          =
        ContinuousLinearMap.smulRight (M₁ := Vec n) (M₂ := ℝ) (R := ℝ) (S := ℝ)
          (EuclideanSpace.proj (𝕜 := ℝ) i) (f' (x.ofLp i)) := by
      ext dx
      simp [ContinuousLinearMap.smulRight_apply]
    exact (hfF.comp x happly).congr_fderiv hlin

  have hFun :
      HasFDerivAt (fun x : Vec n => fun i : Fin n => f (x.ofLp i))
        (ContinuousLinearMap.pi (fun i : Fin n =>
          ContinuousLinearMap.smulRight (M₁ := Vec n) (M₂ := ℝ) (R := ℝ) (S := ℝ)
            (EuclideanSpace.proj (𝕜 := ℝ) i) (f' (x.ofLp i)))) x := by
    refine (hasFDerivAt_pi (𝕜 := ℝ)
        (φ := fun i : Fin n => fun x : Vec n => f (x.ofLp i))
        (φ' := fun i : Fin n =>
          ContinuousLinearMap.smulRight (M₁ := Vec n) (M₂ := ℝ) (R := ℝ) (S := ℝ)
            (EuclideanSpace.proj (𝕜 := ℝ) i) (f' (x.ofLp i)))
        (x := x)).2 ?_
    intro i
    simpa using hcoord i
  have he' :
      HasFDerivAt (fun g : Fin n → ℝ => (EuclideanSpace.equiv (Fin n) ℝ).symm g)
        ((EuclideanSpace.equiv (Fin n) ℝ).symm.toContinuousLinearMap)
        (fun i : Fin n => f (x.ofLp i)) :=
    (ContinuousLinearMap.hasFDerivAt (EuclideanSpace.equiv (Fin n) ℝ).symm.toContinuousLinearMap)
  have hcomp := he'.comp x hFun
  show HasFDerivAt (fun x : Vec n => WithLp.toLp 2 fun i : Fin n => f (x.ofLp i))
    (elemwiseDerivCLM (n := n) f' x) x
  simpa [elemwise, elemwiseDerivCLM, Function.comp_def,
    ContinuousLinearMap.comp_apply] using hcomp

-- ---------------------------------------------------------------------------
-- Coordinatewise ReLU on Euclidean vectors
-- ---------------------------------------------------------------------------

/--
ReLU as a map on Euclidean vectors (coordinatewise `max x 0`).

This is the Euclidean-space analogue of `TorchLean.Tensor.relu`, which maps
`Activation.relu` over a tensor.
-/
def Vec.relu {n : Nat} : Vec n → Vec n :=
  elemwise Activation.relu

/-- Derivative of `relu` at `x`: the diagonal scaling by the scalar ReLU derivative mask. -/
def Vec.reluDerivCLM {n : Nat} (x : Vec n) : Vec n →L[ℝ] Vec n :=
  elemwiseDerivCLM Activation.reluDeriv x

/--
At a point `x` with no zero coordinate, where ReLU has no kink, `relu` has Fréchet derivative
`Vec.reluDerivCLM x`.
-/
theorem Vec.hasFDerivAt_relu {n : Nat} (x : Vec n) (hx : ∀ i : Fin n, x i ≠ 0) :
    HasFDerivAt (relu (n := n)) (reluDerivCLM (n := n) x) x :=
  hasFDerivAt_elemwise (f := Activation.relu) (f' := Activation.reluDeriv)
    x fun i => Activation.hasDerivAt_relu _ (hx i)

-- ---------------------------------------------------------------------------
-- 2-layer MLP: Linear → ReLU → Linear
-- ---------------------------------------------------------------------------

/--
2-layer MLP forward map on Euclidean vectors:

`x ↦ affine W2 b2 (relu (affine W1 b1 x))`.
-/
def Vec.mlp {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim)
    (l2 : Linear ℝ hidDim outDim) : Vec inDim → Vec outDim :=
  fun x =>
    let W1 := Tensor.matrixEquiv ℝ hidDim inDim l1.weight
    let b1 : Vec hidDim := vectorToVec l1.bias
    let W2 := Tensor.matrixEquiv ℝ outDim hidDim l2.weight
    let b2 : Vec outDim := vectorToVec l2.bias
    let z1 := affine (inDim := inDim) (outDim := hidDim) W1 b1 x
    let a1 := relu z1
    affine (inDim := hidDim) (outDim := outDim) W2 b2 a1

/--
Closed-form derivative of `mlp` at `x` as a continuous linear map, the chain-rule composition
`W2 ∘ ReLU'(z1) ∘ W1` with `z1 = W1 x + b1`.
-/
def Vec.mlpDerivCLM {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim)
    (l2 : Linear ℝ hidDim outDim)
    (x : Vec inDim) : Vec inDim →L[ℝ] Vec outDim :=
  let W1 := Tensor.matrixEquiv ℝ hidDim inDim l1.weight
  let W2 := Tensor.matrixEquiv ℝ outDim hidDim l2.weight
  let b1 : Vec hidDim := vectorToVec l1.bias
  let z1 := affine (inDim := inDim) (outDim := hidDim) W1 b1 x
  (Matrix.toEuclideanLin W2).toContinuousLinearMap.comp
    ((reluDerivCLM (n := hidDim) z1).comp (Matrix.toEuclideanLin W1).toContinuousLinearMap)

/--
If every pre-activation coordinate `z1ᵢ` of `W1 x + b1` is nonzero, the 2-layer MLP
(Linear → ReLU → Linear) has Fréchet derivative `Vec.mlpDerivCLM l1 l2 x` at `x`.
-/
theorem Vec.hasFDerivAt_mlp {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim)
    (l2 : Linear ℝ hidDim outDim)
    (x : Vec inDim)
    (hx : ∀ i : Fin hidDim,
      let W1 := Tensor.matrixEquiv ℝ hidDim inDim l1.weight
      let b1 : Vec hidDim := vectorToVec l1.bias
      (affine (inDim := inDim) (outDim := hidDim) W1 b1 x) i ≠ 0) :
    HasFDerivAt (mlp (inDim := inDim) (hidDim := hidDim) (outDim := outDim) l1 l2)
      (mlpDerivCLM (inDim := inDim) (hidDim := hidDim) (outDim := outDim) l1 l2 x) x := by
  dsimp [mlp, mlpDerivCLM]
  let W1 := Tensor.matrixEquiv ℝ hidDim inDim l1.weight
  let b1 : Vec hidDim := vectorToVec l1.bias
  let W2 := Tensor.matrixEquiv ℝ outDim hidDim l2.weight
  let b2 : Vec outDim := vectorToVec l2.bias
  let z1 := affine (inDim := inDim) (outDim := hidDim) W1 b1 x

  have hlin1 :
      HasFDerivAt (affine (inDim := inDim) (outDim := hidDim) W1 b1)
        (Matrix.toEuclideanLin W1).toContinuousLinearMap x :=
    hasFDerivAt_affine (W := W1) (b := b1) x

  have hrelu :
      HasFDerivAt (relu (n := hidDim)) (reluDerivCLM (n := hidDim) z1) z1 :=
    hasFDerivAt_relu (x := z1) (n := hidDim) (hx := by
      intro i
      simpa [z1] using hx i)

  have hlin2 :
      HasFDerivAt (affine (inDim := hidDim) (outDim := outDim) W2 b2)
        (Matrix.toEuclideanLin W2).toContinuousLinearMap (relu z1) :=
    hasFDerivAt_affine (W := W2) (b := b2) (x := relu z1)

  have hcomp1 := hrelu.comp x hlin1
  have hcomp2 := hlin2.comp x hcomp1
  change HasFDerivAt
    ((affine (inDim := hidDim) (outDim := outDim) W2 b2) ∘
      (relu (n := hidDim)) ∘ (affine (inDim := inDim) (outDim := hidDim) W1 b1))
    ((Matrix.toEuclideanLin W2).toContinuousLinearMap ∘SL
      reluDerivCLM (n := hidDim) z1 ∘SL (Matrix.toEuclideanLin W1).toContinuousLinearMap) x
  simpa [z1, ContinuousLinearMap.comp_assoc] using hcomp2

-- ---------------------------------------------------------------------------
-- Connect the certified `VJPOp.backward` to the analytic VJP (adjoint of `fderiv`)
-- ---------------------------------------------------------------------------

/-- The backward pass of an adjointness certificate on vectors is the vector-Jacobian product of
every map `f` whose derivative at `x` the certificate's JVP computes: by adjointness,
`backward x δ` pairs with a tangent `dx` as `δ` pairs with `D dx`.
`Tape.AdjointOp.mlp_backward_eq_fderiv` is an instance. -/
theorem Tape.AdjointOp.backward_eq_fderiv {inDim outDim : Nat}
    (A : Tape.AdjointOp ℝ (.dim inDim .scalar) (.dim outDim .scalar))
    {f : Vec inDim → Vec outDim} {D : Vec inDim →L[ℝ] Vec outDim} (x : Tensor ℝ [inDim])
    (hf : HasFDerivAt f D (vectorToVec x))
    (hjvp : ∀ dx : Tensor ℝ [inDim], vectorToVec (A.jvp x dx) = D (vectorToVec dx))
    (δ : Tensor ℝ [outDim]) :
    vectorToVec (A.op.backward x δ) = (fderiv ℝ f (vectorToVec x)).adjoint (vectorToVec δ) := by
  rw [hf.fderiv]
  apply ext_inner_left ℝ
  intro dxV
  rw [ContinuousLinearMap.adjoint_inner_right]
  have hdot := A.isAdjointPair x (vectorOfVec dxV) δ
  simpa only [dot_eq_inner_vectorToVec, hjvp, vectorToVec_vectorOfVec] using hdot.symm

/--
The adjointness certificate of the MLP, composed from the linear and ReLU certificates. Its proof
field is the dot-level adjointness `⟪JVP,δ⟫ = ⟪dx,VJP⟫`.
-/
def Tape.AdjointOp.mlp {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim)
    (l2 : Linear ℝ hidDim outDim) :
    Tape.AdjointOp ℝ (.dim inDim .scalar) (.dim outDim .scalar) :=
  Tape.AdjointOp.compose
    (Tape.AdjointOp.linear (inDim := inDim) (outDim := hidDim) l1)
    (Tape.AdjointOp.compose (Tape.AdjointOp.relu (s := .dim hidDim .scalar))
      (Tape.AdjointOp.linear (inDim := hidDim) (outDim := outDim) l2))

/--
After vectorizing tensors to Euclidean vectors, the JVP of `mlp` is the analytic derivative
`mlpDerivCLM`.
-/
theorem Tape.AdjointOp.vectorToVec_mlp_jvp {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim)
    (l2 : Linear ℝ hidDim outDim)
    (x dx : Tensor ℝ [inDim]) :
    vectorToVec
    ((Tape.AdjointOp.mlp (inDim := inDim) (hidDim := hidDim) (outDim := outDim) l1 l2).jvp x dx)
      =
    (mlpDerivCLM (inDim := inDim) (hidDim := hidDim) (outDim := outDim) l1 l2 (vectorToVec x))
      (vectorToVec dx) := by
  classical
  -- Name the intermediate pre-activation and its Euclidean version.
  let z1T : Tensor ℝ [hidDim] := Linear.forward (α := ℝ) l1 x
  let xV : Vec inDim := vectorToVec x
  let dxV : Vec inDim := vectorToVec dx
  let W1 := Tensor.matrixEquiv ℝ hidDim inDim l1.weight
  let W2 := Tensor.matrixEquiv ℝ outDim hidDim l2.weight
  let b1 : Vec hidDim := vectorToVec l1.bias
  let z1V : Vec hidDim := affine (inDim := inDim) (outDim := hidDim) W1 b1 xV

  have hz1 : vectorToVec z1T = z1V := by
    simpa [z1T, z1V, xV, W1, b1] using
      (Linear.vectorToVec_forward (inDim := inDim) (outDim := hidDim) (l := l1) (x := x))

  -- Expand the JVP produced by `mlp`.
  have hjvp :
      (Tape.AdjointOp.mlp (inDim := inDim) (hidDim := hidDim) (outDim := outDim) l1 l2).jvp x dx
        =
      Tensor.contract l2.weight
        (Tensor.contract l1.weight dx _ _ [hidDim] .matvec *
          (Tensor.map Activation.reluDeriv (Linear.forward (α := ℝ) l1 x))) _ _ [outDim]
            .matvec := by
    simp [Tape.AdjointOp.mlp, Tape.AdjointOp.compose, Tape.AdjointOp.linear, Tape.AdjointOp.relu,
      VJPOp.linear]

  -- Translate the inner "ReLU JVP" tensor to a Euclidean vector and match it to `reluDerivCLM`.
  let innerT : Tensor ℝ [hidDim] :=
    Tensor.contract l1.weight dx _ _ [hidDim] .matvec *
      (Tensor.map Activation.reluDeriv (Linear.forward (α := ℝ) l1 x))

  have hInner :
      vectorToVec innerT =
        (reluDerivCLM (n := hidDim) z1V)
          ((Matrix.toEuclideanLin W1).toContinuousLinearMap dxV) := by
    ext j
    have hdx1 :
        Tensor.getScalar (Tensor.contract l1.weight dx _ _ [hidDim] .matvec) j =
          ((Matrix.toEuclideanLin W1).toContinuousLinearMap dxV).ofLp j := by
      have h :=
        congrArg (fun v : Vec hidDim => v.ofLp j)
          (vectorToVec_contract_matvec (m := hidDim) (n := inDim) (A := l1.weight) (v := dx))
      simpa [W1, dxV, vectorToVec_ofLp] using h

    have hz1j : Tensor.getScalar z1T j = z1V.ofLp j := by
      have h := congrArg (fun v : Vec hidDim => v.ofLp j) hz1
      simpa [vectorToVec_ofLp] using h

    have hrelu' :
        Tensor.getScalar
            (Tensor.map Activation.reluDeriv (Linear.forward (α := ℝ) l1 x)) j
          =
        Activation.reluDeriv (z1V.ofLp j) := by
      rw [getScalar_map]
      -- Replace `TorchLean.Tensor.getScalar (Linear.forward l1 x) j` by the corresponding
      -- coordinate of `z1V`.
      exact congrArg Activation.reluDeriv hz1j

    have hR :
        ((reluDerivCLM (n := hidDim) z1V)
              ((Matrix.toEuclideanLin W1).toContinuousLinearMap dxV)).ofLp j
          =
        ((Matrix.toEuclideanLin W1).toContinuousLinearMap dxV).ofLp j *
          Activation.reluDeriv (z1V.ofLp j) :=
      -- `reluDerivCLM` is a diagonal `elemwiseDerivCLM`, so coordinate `j` holds by definition.
      rfl

    -- Left side is the elementwise product `dx₁ ⊙ relu'(z₁)` in coordinate form.
    -- Right side is the same coordinate as computed by `reluDerivCLM`.
    rw [hR]
    simp [innerT, vectorToVec_ofLp, Tensor.getScalar_mul, hdx1, hrelu']

  -- Finish: translate the outer mat-vec and compare with `mlpDerivCLM`.
  -- First, rewrite the JVP `Tensor` as a mat-vec against `innerT`.
  have hjvp' :
      (Tape.AdjointOp.mlp (inDim := inDim) (hidDim := hidDim) (outDim := outDim) l1 l2).jvp x dx
        =
      Tensor.contract l2.weight innerT _ _ [outDim] .matvec := by
    simpa [innerT] using hjvp

  -- Both sides are `W2` applied to the same hidden vector.
  -- Use `vectorToVec_contract_matvec` for the tensor mat-vec, and unfold `mlpDerivCLM`.
  calc
    vectorToVec
        ((Tape.AdjointOp.mlp (inDim := inDim) (hidDim := hidDim) (outDim := outDim) l1 l2).jvp x dx)
        = (Matrix.toEuclideanLin W2).toContinuousLinearMap (vectorToVec innerT) := by
            simpa [hjvp', W2] using
              (vectorToVec_contract_matvec (m := outDim) (n := hidDim) (A := l2.weight)
                (v := innerT))
    _ =
        (Matrix.toEuclideanLin W2).toContinuousLinearMap
          ((reluDerivCLM (n := hidDim) z1V)
            ((Matrix.toEuclideanLin W1).toContinuousLinearMap dxV)) := by
            simpa using congrArg
              (fun v : Vec hidDim => (Matrix.toEuclideanLin W2).toContinuousLinearMap v) hInner
    _ = (mlpDerivCLM (inDim := inDim) (hidDim := hidDim) (outDim := outDim) l1 l2 xV) dxV := by
            simp [mlpDerivCLM, xV, z1V, W1, W2, b1, ContinuousLinearMap.comp_apply]

/--
The input backward of the 2-layer MLP `VJPOp` over `ℝ`, for fixed weights. If no
pre-activation coordinate is zero, then after vectorization
`(Tape.AdjointOp.mlp l1 l2).op.backward x δ` equals the analytic VJP
`(fderiv ℝ (Vec.mlp l1 l2) x).adjoint δ`.
-/
theorem Tape.AdjointOp.mlp_backward_eq_fderiv {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim)
    (l2 : Linear ℝ hidDim outDim)
    (x : Tensor ℝ [inDim])
    (hx : ∀ i : Fin hidDim,
      let W1 := Tensor.matrixEquiv ℝ hidDim inDim l1.weight
      let b1 : Vec hidDim := vectorToVec l1.bias
      (affine (inDim := inDim) (outDim := hidDim) W1 b1 (vectorToVec x)) i ≠ 0) :
    ∀ δ : Tensor ℝ [outDim],
      vectorToVec ((Tape.AdjointOp.mlp (inDim := inDim) (hidDim := hidDim) (outDim := outDim)
          l1 l2).op.backward x δ)
        =
      (fderiv ℝ (Vec.mlp (inDim := inDim) (hidDim := hidDim) (outDim := outDim) l1 l2)
        (vectorToVec x)).adjoint (vectorToVec δ) := fun δ =>
  Tape.AdjointOp.backward_eq_fderiv _ x (hasFDerivAt_mlp l1 l2 (vectorToVec x) hx)
    (Tape.AdjointOp.vectorToVec_mlp_jvp l1 l2 x) δ

end
end TorchLean
