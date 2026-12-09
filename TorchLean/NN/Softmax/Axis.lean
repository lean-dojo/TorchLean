/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax.Correctness
public import TorchLean.Tensor.Algebra

/-!
# Softmax at arbitrary rank

Each output coordinate belongs to one last-axis row. At every tensor rank the stable
innermost specification equals the vector softmax of the selected row, with no uniqueness
assumption on the maximum. Selecting that row is a linear map (`rowCLM`), so the vector softmax
derivative applies after row selection: `hasFDerivAt_innermost` gives the Fréchet derivative
`innermostDerivCLM`, `fderiv_innermost` shows that it applies `Softmax.innermostBackward`, and
`dot_innermostBackward` shows that this backward map is self-adjoint.

Coordinate functions give the finite-dimensional space on which we differentiate. Constructing
the input tensor and reading the output are explicit in the derivative statement.
-/

@[expose] public section

namespace TorchLean.Softmax

open Shape
open TorchLean.Tensor
open scoped BigOperators

noncomputable section

/-- Read one last-axis row from a tensor's coordinate function. -/
def rowVector {s : Shape} (x : Shape.Coord s → ℝ) (p : Shape.Coord s) :
    Vec (Shape.rowWidth s) :=
  WithLp.toLp 2 fun j => x (Shape.Coord.updateLast p j)

end
end TorchLean.Softmax

namespace TorchLean.Vec
noncomputable section
open scoped BigOperators

/-- The only coordinate of a one-entry softmax is one. -/
theorem softmax_fin_one (x : Vec 1) (j : Fin 1) : Vec.softmax x j = 1 := by
  have hj : j = 0 := Subsingleton.elim _ _
  subst j
  simp [Vec.softmax_apply, Vec.sumExp, Real.exp_ne_zero]

end
end TorchLean.Vec

namespace TorchLean.Softmax
open Shape
open TorchLean.Tensor
open scoped BigOperators
noncomputable section

/-- A selected row is the vectorization of the tensor's row through the coordinate. -/
theorem rowVector_eq_vectorToVec {s : Shape} (x : Tensor ℝ s) (p : Shape.Coord s) :
    rowVector (fun q => x q) p = vectorToVec (x.row p) := by
  ext j
  rw [rowVector, PiLp.toLp_apply, vectorToVec_ofLp, Tensor.getScalar_eq_apply, row_apply]

/-- The stable innermost specification is the analytic vector softmax on the selected row. -/
theorem innermost_apply_row {s : Shape} (x : Tensor ℝ s) (p : Shape.Coord s) :
    (innermost x) p =
      Vec.softmax (rowVector (fun q => x q) p) (Shape.Coord.getLast p) := by
  rw [innermost_apply x none p]
  by_cases hs : s = .scalar
  · subst hs
    exact (Vec.softmax_fin_one _ _).symm
  · simp only [hs, ↓reduceIte, Option.map_none]
    rw [rowVector_eq_vectorToVec]
    simpa only [vectorToVec_ofLp] using congrArg (fun v : Vec _ => v (Shape.Coord.getLast p))
      (vectorToVec_vec (x.row p))

/-- `rowVector · p`, which reads the last-axis row through `p`, as a continuous linear map on
coordinate functions. -/
def rowCLM {s : Shape} (p : Shape.Coord s) :
    (Shape.Coord s → ℝ) →L[ℝ] Vec (Shape.rowWidth s) := by
  classical
  let linear : (Shape.Coord s → ℝ) →ₗ[ℝ] Vec (Shape.rowWidth s) :=
    { toFun := fun x => rowVector x p
      map_add' := by
        intro x y
        ext j
        simp [rowVector]
      map_smul' := by
        intro a x
        ext j
        simp [rowVector] }
  exact ⟨linear, LinearMap.continuous_of_finiteDimensional (f := linear)⟩

/-- `rowCLM p` maps `x` to `rowVector x p`. -/
@[simp] theorem rowCLM_apply {s : Shape} (p : Shape.Coord s) (x : Shape.Coord s → ℝ) :
    rowCLM p x = rowVector x p := rfl

/-- The derivative of `Softmax.innermost` at `x`. Its coordinate `p` applies the vector softmax
derivative at the row of `x` through `p` to the row of the direction through `p`, read at the
last index of `p`. -/
def innermostDerivCLM {s : Shape} (x : Shape.Coord s → ℝ) :
    (Shape.Coord s → ℝ) →L[ℝ] (Shape.Coord s → ℝ) :=
  ContinuousLinearMap.pi fun p =>
    (EuclideanSpace.proj (𝕜 := ℝ) (Shape.Coord.getLast p)).comp
      ((Vec.softmaxDerivCLM (rowVector x p)).comp (rowCLM p))

/-- At every tensor rank, the stable softmax `Softmax.innermost`, read through coordinate
functions, has Fréchet derivative `innermostDerivCLM x` at `x`. -/
theorem hasFDerivAt_innermost {s : Shape} (x : Shape.Coord s → ℝ) :
    HasFDerivAt
      (fun z : Shape.Coord s → ℝ =>
        fun p => (innermost (TorchLean.Tensor.ofCoordFn z)) p)
      (innermostDerivCLM x) x := by
  have hcoord (p : Shape.Coord s) :
      HasFDerivAt
        (fun z : Shape.Coord s → ℝ =>
          Vec.softmax (rowVector z p) (Shape.Coord.getLast p))
        ((EuclideanSpace.proj (𝕜 := ℝ) (Shape.Coord.getLast p)).comp
          ((Vec.softmaxDerivCLM (rowVector x p)).comp (rowCLM p))) x := by
    simpa only [Function.comp_def, rowCLM_apply, EuclideanSpace.coe_proj] using
      (EuclideanSpace.proj (𝕜 := ℝ) (Shape.Coord.getLast p)).hasFDerivAt.comp x
        ((Vec.hasFDerivAt_softmax (rowCLM p x)).comp x (rowCLM p).hasFDerivAt)
  have h := (hasFDerivAt_pi (𝕜 := ℝ)).mpr hcoord
  have hfun :
      (fun z : Shape.Coord s → ℝ =>
        fun p => (innermost (TorchLean.Tensor.ofCoordFn z)) p) =
      (fun z : Shape.Coord s → ℝ =>
        fun p => Vec.softmax (rowVector z p) (Shape.Coord.getLast p)) := by
    funext z p
    rw [innermost_apply_row]
    simp only [TorchLean.Tensor.get_ofCoordFn]
  rw [hfun]
  exact h

end
end TorchLean.Softmax

namespace TorchLean.Vec
noncomputable section
open scoped BigOperators

/-- On one-entry vectors every entry of `Vec.softmaxJVP x dx` is zero. -/
theorem softmaxJVP_fin_one (x dx : Vec 1) (j : Fin 1) :
    Vec.softmaxJVP x dx j = 0 := by
  have hj : j = 0 := Subsingleton.elim _ _
  subst j
  simp [Vec.softmaxJVP_apply, Vec.softmax_fin_one, Vec.inner_eq_sum_mul]

end
end TorchLean.Vec

namespace TorchLean.Softmax
open Shape
open TorchLean.Tensor
open scoped BigOperators
noncomputable section

/-- At every coordinate `p`, `Softmax.innermostBackward x dx` is the vector softmax JVP of the
rows of `x` and `dx` through `p`, read at the last index of `p`. -/
theorem innermostBackward_apply_row {s : Shape}
    (x dx : Tensor ℝ s) (p : Shape.Coord s) :
    (innermostBackward x dx) p =
      Vec.softmaxJVP (rowVector (fun q => x q) p) (rowVector (fun q => dx q) p)
        (Shape.Coord.getLast p) := by
  rw [innermostBackward_apply x dx none p]
  split_ifs with hs
  · subst hs
    exact (Vec.softmaxJVP_fin_one _ _ _).symm
  · rw [rowVector_eq_vectorToVec, rowVector_eq_vectorToVec]
    change (Tensor.softmaxBackward (x.row p) (dx.row p) ⟨0, Nat.one_pos⟩).getScalar
      (Shape.Coord.getLast p) = _
    simpa only [vectorToVec_ofLp] using congrArg (fun v : Vec _ => v (Shape.Coord.getLast p))
      (vectorToVec_softmaxBackward (x.row p) (dx.row p))

/-- `innermostDerivCLM x` maps `dx` to `Softmax.innermostBackward` of the tensors built from `x` and
`dx`. -/
theorem innermostDerivCLM_apply {s : Shape} (x dx : Shape.Coord s → ℝ) :
    innermostDerivCLM x dx =
      fun p => (innermostBackward
        (TorchLean.Tensor.ofCoordFn x)
        (TorchLean.Tensor.ofCoordFn dx)) p := by
  funext p
  rw [innermostBackward_apply_row]
  simp only [TorchLean.Tensor.get_ofCoordFn]
  change (Vec.softmaxDerivCLM (rowVector x p) (rowVector dx p)) (Shape.Coord.getLast p) = _
  rw [Vec.softmaxJVP_eq_deriv]

/-- At every tensor rank, the Fréchet derivative of `Softmax.innermost` at `x`, applied to `dx`,
is `Softmax.innermostBackward` of the tensors built from `x` and `dx`. -/
theorem fderiv_innermost {s : Shape} (x dx : Shape.Coord s → ℝ) :
    fderiv ℝ
      (fun z : Shape.Coord s → ℝ =>
        fun p => (innermost (TorchLean.Tensor.ofCoordFn z)) p) x dx =
      fun p => (innermostBackward
        (TorchLean.Tensor.ofCoordFn x)
        (TorchLean.Tensor.ofCoordFn dx)) p := by
  rw [(hasFDerivAt_innermost x).fderiv]
  exact innermostDerivCLM_apply x dx

/-- At every tensor rank, `Softmax.innermostBackward x` is self-adjoint for the pairing
`Tensor.dotProduct`. -/
theorem dot_innermostBackward {s : Shape} (x dx δ : Tensor ℝ s) :
    Tensor.dotProduct (innermostBackward x dx) δ =
      Tensor.dotProduct dx (innermostBackward x δ) := by
  induction s with
  | scalar =>
      simp [innermostBackward, Tensor.dotProduct]
  | dim n s ih =>
      cases s with
      | scalar =>
          change Tensor.dotProduct (Tensor.softmaxBackward x dx ⟨0, Nat.one_pos⟩) δ =
            Tensor.dotProduct dx (Tensor.softmaxBackward x δ ⟨0, Nat.one_pos⟩)
          rw [dot_eq_inner_vectorToVec, dot_eq_inner_vectorToVec,
            vectorToVec_softmaxBackward, vectorToVec_softmaxBackward]
          exact Vec.inner_softmaxJVP_comm (vectorToVec x) (vectorToVec dx) (vectorToVec δ)
      | dim m s =>
          cases n with
          | zero => simp [dot_eq_sum_unstack]
          | succ n =>
              change Tensor.dotProduct
                (Tensor.stackLeading fun i => innermostBackward (x.unstack i) (dx.unstack i))
                δ = Tensor.dotProduct dx
                  (Tensor.stackLeading fun i => innermostBackward (x.unstack i) (δ.unstack i))
              simp only [dot_eq_sum_unstack, Tensor.unstack_stackLeading]
              refine Finset.sum_congr rfl fun i _ => ?_
              simpa only [dot_eq_sum_unstack] using
                ih (x.unstack i) (dx.unstack i) (δ.unstack i)

end

end TorchLean.Softmax
