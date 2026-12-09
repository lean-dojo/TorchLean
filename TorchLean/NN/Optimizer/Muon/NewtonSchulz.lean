/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Optimizer.Muon
public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.LinearAlgebra.Matrix

/-!
# Newton-Schulz Muon Backend

The trainer's Muon orthogonalizer (`optim.Muon.NewtonSchulz.orthogonalizer` in
`TorchLean.NN.Optimizer.Update`) normalizes a matrix and runs `optim.Muon.NewtonSchulz.iter`, which
takes each step through the smaller Gram matrix (`optim.Muon.rowStep` when `m ≤ n`,
`optim.Muon.columnStep` otherwise): that is `optim.Muon.newtonSchulz`. It then multiplies the result
by the shape scale $\sqrt{\max(1,m/n)}$. This module packages `optim.Muon.newtonSchulz`, the
direction before the shape scale, as a checked approximate backend with a residual post-check
(`NewtonSchulz.residualChecked`). In floating point the backend computes what the trainer computes
before that scale. The residual check is a premise: its success predicate is the residual bound
itself, and nothing here tests it at run time or proves that the iteration converges. The iteration
without normalization is an exact backend on a buffer that has exact column Gram and that one step
fixes (`NewtonSchulz.fixedPointChecked`).

The Gram contracts of `TorchLean.NN.Optimizer.Muon` are column-oriented. For `m ≥ n` a converged
iteration has orthonormal columns, the target $Q^\mathsf{T}Q=I$ of the check; after the shape scale
the target would be $\max(1,m/n)\,I$, so the check is on the direction before it, and the trainer
moves along $\sqrt{\max(1,m/n)}$ times the checked direction, a scale of one when `m ≤ n`. For
`m < n` the iteration aims at orthonormal rows instead, and no real `m × n` matrix has `n`
orthonormal columns. Over ℝ the iteration multiplies a matrix with orthonormal columns by
`optim.Muon.NewtonSchulz.gain` (`optim.Muon.newtonSchulz_of_hasExactColumnGram`); exact certificates
come from the QR backend (`TorchLean.NN.Optimizer.Muon.QR`).

Over every commutative semiring the row step equals the column step, and both equal the textbook
order $aX+bXG+c(XG)G$ (`optim.Muon.rowStep_eq_columnStep`, `optim.Muon.columnStep_eq`), so a fact
about one form over ℝ is a fact about the step the trainer runs; in floating point the three round
differently. The real-valued facts about one step at an exactly column-orthogonal matrix live in
`TorchLean.NN.Optimizer.Muon.QR`, and those about the whole iteration at such a matrix in
`TorchLean.NN.Optimizer.Muon.Equivariance`.

We wrote the step by hand from `newtonschulz5` in Jordan et al. (2024), "Muon: An optimizer for
hidden layers in neural networks", blog post, https://kellerjordan.github.io/posts/muon/. That
function casts the matrix to bfloat16, divides it by its Frobenius norm plus `1e-7`, transposes a
tall input and runs 5 steps of $A=XX^\mathsf{T}$, $B=bA+cA^2$, $X\mapsto aX+BX$. Over ℝ our
column form is the same polynomial in either orientation, since
$(XX^\mathsf{T})^kX=X(X^\mathsf{T}X)^k$. `NewtonSchulz.iter` takes the scalar type, coefficients
and step count from the caller and doesn't normalize: under the blog's coefficients
`(3.4445, -4.7750, 2.0315)` one step sends a singular value of 2 to about 33.7, which is why the
orthogonalizer normalizes first, as `newtonschulz5` does.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

namespace optim.Muon

variable {α : Type} [Storage α] [Context α]

/-! ## The step in other orders -/

section Semiring

variable {R : Type} [Storage R] [CommSemiring R] {k m n : Nat}

open Tensor (matrixEquiv)
open scoped Matrix

/-- Over every commutative semiring the row and column forms of a Newton-Schulz step agree:
$(bXX^\mathsf{T}+c(XX^\mathsf{T})^2)X=X(bX^\mathsf{T}X+c(X^\mathsf{T}X)^2)$. -/
theorem rowStep_eq_columnStep (coeffs : NewtonSchulz.Coeffs R) (X : Tensor R [m, n]) :
    rowStep coeffs X = columnStep coeffs X := by
  apply (matrixEquiv R m n).injective
  simp only [rowStep, columnStep, matrixEquiv_add, matrixEquiv_scale, matrixEquiv_matmul,
    matrixEquiv_permute_adjacentSwap, Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul,
    Matrix.mul_smul, Matrix.mul_assoc]

/-- Over every commutative semiring the column step is $aX+bXG+c(XG)G$, `G` the column Gram
matrix. In floating point this order rounds differently from `columnStep`'s. -/
theorem columnStep_eq (coeffs : NewtonSchulz.Coeffs R) (X : Tensor R [m, n]) :
    columnStep coeffs X =
      (Tensor.scale X coeffs.a + Tensor.scale (Tensor.matmul X (columnGram X)) coeffs.b) +
        Tensor.scale (Tensor.matmul (Tensor.matmul X (columnGram X)) (columnGram X)) coeffs.c := by
  apply (matrixEquiv R m n).injective
  simp only [columnStep, columnGram, matrixEquiv_add, matrixEquiv_scale, matrixEquiv_matmul,
    matrixEquiv_permute_adjacentSwap, Matrix.mul_add, Matrix.mul_smul, Matrix.mul_assoc, add_assoc]

end Semiring

/-! ## The checked backend of the trainer's iteration -/

/--
Wraps any orthogonalizer as a checked approximate backend whose success predicate is the
Gram-residual bound on its output.
-/
def Orthogonalizer.residualChecked {m n : Nat} (eps : α)
    (orthogonalizer : Orthogonalizer α (.dim m (.dim n .scalar))) :
    CheckedApproxOrthogonalizer α m n eps :=
  { orthogonalizer := orthogonalizer
    Success := ApproxOrthogonalizesBuffer eps orthogonalizer
    certified := fun _ hresidual => hresidual }

/--
Newton-Schulz as a checked approximate backend: the orthogonalizer is
`optim.Muon.newtonSchulz config`, the trainer's direction before its shape scale
(`optim.Muon.NewtonSchulz.orthogonalizer config [m, n]` multiplies it by $\sqrt{\max(1,m/n)}$, which
is one when `m ≤ n`), and the success predicate is a post-check that its output meets the
Gram-residual bound. Over ℝ a matrix with orthonormal columns passes when the square of the
iteration's factor on it is within `eps` of one (`optim.Muon.NewtonSchulz.residualChecked_success`).

Scope: the bound is on the column Gram matrix $Q^\mathsf{T}Q$, so the certificate is for `m ≥ n`.
For `m < n` the trainer still runs the iteration, through the row Gram matrix, but no real
`m × n` matrix has `n` orthonormal columns, so the check cannot pass with a small `eps` and such a
direction has no certificate here.
-/
def NewtonSchulz.residualChecked {m n : Nat} (config : Config α) (eps : α) :
    CheckedApproxOrthogonalizer α m n eps :=
  Orthogonalizer.residualChecked eps { apply := newtonSchulz config }

/-! ## Fixed points of the iteration without normalization -/

/--
The step `NewtonSchulz.iter` takes, `rowStep` when `m ≤ n` and `columnStep` otherwise, leaves
`buffer` unchanged.

The condition is local. It is the algebraic fact an exact backend needs once the iteration has
reached a stable direction, and nothing here proves that the iteration converges to one.
-/
def NewtonSchulz.FixedPoint {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs α) (buffer : MatrixTensor α m n) : Prop :=
  (if m ≤ n then rowStep coeffs else columnStep coeffs) buffer = buffer

/--
If one Newton-Schulz step fixes a buffer, then any finite number of Newton-Schulz iterations fixes
the same buffer.
-/
theorem NewtonSchulz.FixedPoint.iter_eq {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs α) (steps : Nat) (buffer : MatrixTensor α m n)
    (hfixed : FixedPoint coeffs buffer) :
    NewtonSchulz.iter coeffs steps buffer = buffer :=
  Function.iterate_fixed hfixed steps

/--
An exact-column-orthogonal buffer that is fixed by one Newton-Schulz step is exactly orthogonalized
by every finite Newton-Schulz iteration without normalization.
-/
theorem NewtonSchulz.exactOrthogonalizesBuffer {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs α) (steps : Nat) (buffer : MatrixTensor α m n)
    (hgram : HasExactColumnGram buffer)
    (hfixed : NewtonSchulz.FixedPoint coeffs buffer) :
    ExactOrthogonalizesBuffer { apply := NewtonSchulz.iter coeffs steps } buffer := by
  change HasExactColumnGram (NewtonSchulz.iter coeffs steps buffer)
  rw [NewtonSchulz.FixedPoint.iter_eq coeffs steps buffer hfixed]
  exact hgram

/--
The Newton-Schulz iteration without normalization (`NewtonSchulz.iter`) as a checked exact backend
for directions that are already stable.

The success predicate asks that the input buffer have exact column Gram and be a fixed point of one
Newton-Schulz step, so every number of steps returns the buffer itself. Over `ℝ` with $a+b+c=1$, the
fixed-point half follows from exact column Gram
(`optim.Muon.NewtonSchulz.fixedPointChecked_success`). The trainer's orthogonalizer normalizes first
and is not this backend.
-/
def NewtonSchulz.fixedPointChecked {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs α) (steps : Nat) :
    CheckedExactOrthogonalizer α m n :=
  { orthogonalizer := { apply := NewtonSchulz.iter coeffs steps }
    Success := fun buffer => HasExactColumnGram buffer ∧ NewtonSchulz.FixedPoint coeffs buffer
    certified := fun buffer hsuccess =>
      NewtonSchulz.exactOrthogonalizesBuffer coeffs steps buffer hsuccess.1 hsuccess.2 }

end optim.Muon

end TorchLean
