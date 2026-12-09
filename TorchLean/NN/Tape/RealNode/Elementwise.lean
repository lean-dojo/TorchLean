/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.RealNode.Context
public import TorchLean.NN.FDeriv.Elementwise
public import TorchLean.NN.FDeriv.TensorVectorization

/-!
# Elementwise tape nodes

The node `elemwise idx f f'` applies a scalar function `f` to every coordinate of a context entry,
and its JVP and VJP multiply by `f'` coordinatewise. Its certificate `elemwiseFDeriv` needs only the
scalar fact `HasDerivAt f (f' z) z` at every `z`, and `elemwiseFDerivAt` needs it at each coordinate
of one basepoint. We take the named pointwise operators (ReLU, sigmoid, tanh, the square root and
the others) from the operator arms of `Tape.LawfulNode.ofArm` and their `op_cert` certificates.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (size size_cons)

namespace TorchLean

open TorchLean.Tensor

noncomputable section

open scoped BigOperators

namespace CtxVec
open TorchLean.CtxVec
open TorchLean.Vec (elemwiseDerivCLM)

/-- `CtxVec.get` specialized to vector shapes. -/
def getVec {Γ : List Shape} {n : Nat} (idx : Idx Γ (.dim n .scalar))
    (x : CtxVec Γ) : Vec n :=
  LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ
    (finCongr (by simp : Shape.size (Shape.dim n .scalar) = n))
    (CtxVec.get (Γ := Γ) (s := .dim n .scalar) idx x)

/-- `CtxVec.getCLM` specialized to vector shapes `.dim n .scalar`. -/
def getVecCLM {Γ : List Shape} {n : Nat} (idx : Idx Γ (.dim n .scalar)) :
    CtxVec Γ →L[ℝ] Vec n :=
  (LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (finCongr (by simp :
      Shape.size (Shape.dim n .scalar) = n))).toContinuousLinearEquiv.toContinuousLinearMap.comp
    (CtxVec.getCLM (Γ := Γ) (s := .dim n .scalar) idx)

/-- The vector-shaped context lookup agrees with `getVec`, size cast included. -/
@[simp] theorem getVecCLM_apply {Γ : List Shape} {n : Nat}
    (idx : Idx Γ (.dim n .scalar)) (x : CtxVec Γ) :
    getVecCLM (Γ := Γ) (n := n) idx x = getVec (Γ := Γ) (n := n) idx x := by
  -- Here and below, simp leaves out `size_cons`. It would rewrite the sizes inside `Fin` types
  -- before the cast and `ofFn` lemmas match.
  simp [getVecCLM, getVec, CtxVec.getCLM_apply, -Shape.size_cons]

-- ---------------------------------------------------------------------------
-- Generic elementwise nodes on flattened tensors
-- ---------------------------------------------------------------------------

end CtxVec

namespace Tape.LawfulNode
open CtxVec
open Vec (elemwiseDerivCLM)

/-- `elemwise idx f f'` applies `f` to every coordinate of the context entry at `idx`. Its JVP and
VJP multiply each coordinate of the tangent or cotangent by `f'` at the matching input. -/
def elemwise {Γ : List Shape} {s : Shape} (idx : Idx Γ s) (f f' : ℝ → ℝ) :
    LawfulNode (α := ℝ) Unit Γ s :=
  let n : Nat := Shape.size s
  LawfulNode.ofFn (Γ := Γ) (τ := s)
    (f := fun xV =>
      WithLp.toLp 2 (fun i : Fin n => f (CtxVec.get (Γ := Γ) (s := s) idx xV i)))
    (jvp := fun xV dxV =>
      WithLp.toLp 2 (fun i : Fin n =>
        (CtxVec.get (Γ := Γ) (s := s) idx dxV i) * f' (CtxVec.get (Γ := Γ) (s := s) idx xV i)))
    (vjp := fun xV δ =>
      CtxVec.single (Γ := Γ) (s := s) idx
        (WithLp.toLp 2 (fun i : Fin n => δ i * f' (CtxVec.get (Γ := Γ) (s := s) idx xV i))))
    (correct_inner := by
      intro xV dxV δ
      classical
      -- First use the context adjointness, then expand both inners.
      simp [CtxVec.inner_get_single]
      simp [Vec.inner_eq_sum_mul, mul_assoc, mul_comm])

/-- If `f` has derivative `f' xᵢ` at every coordinate `xᵢ` of the entry at `idx`, the `elemwise`
node has a Fréchet derivative at `xV` and its JVP is that derivative. -/
def elemwiseFDerivAt {Γ : List Shape} {s : Shape} (idx : Idx Γ s) (f f' : ℝ → ℝ) (xV : CtxVec Γ)
    (hf : ∀ i : Fin (Shape.size s),
      HasDerivAt f (f' (CtxVec.get (Γ := Γ) (s := s) idx xV i)) (CtxVec.get (Γ := Γ) (s := s) idx xV
        i)) :
    Tape.NodeData.FDerivCorrectAt (elemwise (Γ := Γ) (s := s) idx f f').toNodeData () xV := by
  classical
  let n : Nat := Shape.size s
  refine
    { deriv :=
        (elemwiseDerivCLM (n := n) f' (CtxVec.get (Γ := Γ) (s := s) idx xV)).comp
          (CtxVec.getCLM (Γ := Γ) (s := s) idx)
      hasFDerivAt := ?_
      jvp_eq := ?_ }
  · have hget :
        HasFDerivAt (fun x : CtxVec Γ => CtxVec.get (Γ := Γ) (s := s) idx x)
          (CtxVec.getCLM (Γ := Γ) (s := s) idx) xV :=
      CtxVec.hasFDerivAt_get idx xV
    have helem :
        HasFDerivAt (Vec.elemwise (n := n) f) (elemwiseDerivCLM (n := n) f' (CtxVec.get (Γ := Γ) (s
          := s) idx xV))
          (CtxVec.get (Γ := Γ) (s := s) idx xV) :=
      Vec.hasFDerivAt_elemwise (n := n) (x := CtxVec.get (Γ := Γ) (s := s) idx xV) (f := f) (f' :=
        f') hf
    have hcomp := helem.comp xV hget
    have hforward :
        (Vec.elemwise (n := n) f ∘ fun x : CtxVec Γ => CtxVec.get (Γ := Γ) (s := s) idx x)
          =
        (fun xV : CtxVec Γ =>
          WithLp.toLp 2 fun i => f ((CtxVec.get (Γ := Γ) (s := s) idx xV).ofLp i)) := by
      funext x
      ext i
      simp [Vec.elemwise]
    rw [hforward] at hcomp
    simpa [elemwise, LawfulNode.forwardVec_ofFn, Vec.elemwise, n,
      ContinuousLinearMap.comp_apply] using
      hcomp
  · intro dxV
    ext i
    simp [elemwise, LawfulNode.jvpVec_ofFn, elemwiseDerivCLM, ContinuousLinearMap.comp_apply, n,
      CtxVec.getCLM_apply]

/-- If `f` has derivative `f' z` at every `z`, the `elemwise` node is `FDerivCorrect`, built
from `elemwiseFDerivAt` at each basepoint. -/
def elemwiseFDeriv {Γ : List Shape} {s : Shape} (idx : Idx Γ s) (f f' : ℝ → ℝ)
    (hf : ∀ z, HasDerivAt f (f' z) z) :
    Tape.NodeData.FDerivCorrect (elemwise (Γ := Γ) (s := s) idx f f').toNodeData () where
  deriv xV :=
    (elemwiseDerivCLM (n := Shape.size s) f' (CtxVec.get (Γ := Γ) (s := s) idx xV)).comp
      (CtxVec.getCLM (Γ := Γ) (s := s) idx)
  hasFDerivAt xV := (elemwiseFDerivAt (Γ := Γ) (s := s) idx f f' xV fun _ => hf _).hasFDerivAt
  jvp_eq xV := (elemwiseFDerivAt (Γ := Γ) (s := s) idx f f' xV fun _ => hf _).jvp_eq

end Tape.LawfulNode

end

end TorchLean
