/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Optimizer.Muon.Certificates
public import TorchLean.NN.Optimizer.Muon.NewtonSchulz
public import TorchLean.Tensor.Factorization.Orthonormal
public import TorchLean.Tensor.LinearAlgebra.Matrix

/-!
# QR Muon Backend and Real-Valued Certificates

The QR backend returns the `Q` factor of classical Gram-Schmidt over `ℝ`, and positive pivots of the
`R` factor make it an exact Muon backend.

This module also holds the real-valued facts about `columnGram` and about one Newton-Schulz step
(`optim.Muon.columnStep`) at a multiple of an exactly column-orthogonal matrix. The matrix lemmas
they use hold over every commutative semiring, but `HasExactColumnGram` needs the identity matrix of
a `Context` scalar, so they are stated over `ℝ` only. They say nothing about a floating-point
`Context`, where the step rounds. The facts about the whole iteration at such a matrix are in
`TorchLean.NN.Optimizer.Muon.Equivariance`.

The backend and its proofs are ours, written by hand from the definitions. Gram-Schmidt meets the
exact contract with a different matrix from the one Newton-Schulz aims at. The buffer with rows
$(1,1)$ and $(0,1)$ is its own $R$, with pivots 1 and 1, so its $Q$ is the identity, while its
polar factor $UV^\mathsf{T}$ is the clockwise rotation by about 26.6 degrees, with rows
$(2/\sqrt5,1/\sqrt5)$ and $(-1/\sqrt5,2/\sqrt5)$. Both are orthogonal, so a backend returning
either one meets `ExactOrthogonalizesBuffer` on that buffer.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
-- Before `namespace TorchLean`, where `Matrix` would name `TorchLean.Matrix`.
open scoped Matrix

namespace TorchLean

open Tensor Factorization
open Tensor (matrixEquiv)

namespace optim.Muon

variable {α : Type} [Storage α] [Context α]

/--
QR orthogonalizer: the `Q` factor `(Tensor.qr buffer .sameShape).q` of classical Gram-Schmidt on
the buffer's columns. It is defined over `ℝ`, so it is noncomputable and is a backend for proofs
only.
-/
noncomputable def QR.orthogonalizer {m n : Nat} :
    Orthogonalizer ℝ (.dim m (.dim n .scalar)) :=
  { apply := fun buffer => (Tensor.qr buffer .sameShape).q }

/--
Positive pivots: every diagonal entry of `(Tensor.qr buffer .sameShape).r`, the `R` factor of the
real-valued Gram-Schmidt specification, is positive. A native QR kernel is outside the statement.
-/
def QR.HasPositivePivots {m n : Nat} (buffer : MatrixTensor ℝ m n) : Prop :=
  ∀ j : Fin n, 0 < get2 (Tensor.qr buffer .sameShape).r j j

/-! ## Column Gram entries -/

/-- Entries of the column Gram matrix are inner products of columns. -/
theorem get2_columnGram {m n : Nat} (Q : MatrixTensor ℝ m n) (i j : Fin n) :
    get2 (columnGram Q) i j = ∑ r : Fin m, get2 Q r i * get2 Q r j := by
  unfold columnGram
  rw [get2_matmul_eq_sum]
  exact Finset.sum_congr rfl fun r _ => by rw [get2_permute_adjacentSwap]

/-- Scaling a matrix by `k` scales every column Gram entry by `k * k`. -/
theorem get2_columnGram_scale {m n : Nat} (Q : MatrixTensor ℝ m n) (k : ℝ) (i j : Fin n) :
    get2 (columnGram (Tensor.scale Q k)) i j = get2 (columnGram Q) i j * (k * k) := by
  rw [get2_columnGram, get2_columnGram, Finset.sum_mul]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [get2_scale, get2_scale]
  ring

/-! ## Scaling exactly column-orthogonal matrices -/

/-- Over ℝ, if $Q^\mathsf{T}Q=I$ and $k^2=1$, then $kQ$ has exact column Gram. -/
theorem HasExactColumnGram.scale {m n : Nat}
    (Q : MatrixTensor ℝ m n) (k : ℝ)
    (hgram : HasExactColumnGram Q) (hk : k * k = 1) :
    HasExactColumnGram (Tensor.scale Q k) := by
  have hgram' : columnGram Q = Tensor.eye (α := ℝ) n := hgram
  unfold HasExactColumnGram
  apply ext_get2
  intro i j
  rw [get2_columnGram_scale, hgram', hk, mul_one]

/--
Over ℝ, if $Q^\mathsf{T}Q=I$, $|k^2-1|\leq\varepsilon$ and $0\leq\varepsilon$, then every entry of
the Gram residual of $kQ$ is at most $\varepsilon$ in absolute value.
-/
theorem HasExactColumnGram.hasApproxColumnGram_scale {m n : Nat}
    (Q : MatrixTensor ℝ m n) (k eps : ℝ)
    (hgram : HasExactColumnGram Q)
    (herr : Algebraic.abs (k * k - 1) ≤ eps)
    (heps : 0 ≤ eps) :
    HasApproxColumnGram eps (Tensor.scale Q k) := by
  intro i j
  have hgram' : columnGram Q = Tensor.eye (α := ℝ) n := hgram
  -- The residual of the scaled matrix is `(k * k - 1)` times the identity entry.
  have hresidual :
      get2 (columnGramResidual (Tensor.scale Q k)) i j =
        get2 (Tensor.eye (α := ℝ) n) i j * (k * k - 1) := by
    unfold columnGramResidual
    rw [get2_sub, get2_columnGram_scale, hgram']
    ring
  rw [hresidual, get2_eye]
  by_cases hij : i = j
  · simpa [hij] using herr
  · simpa [hij, Algebraic.abs, MathFunctions.abs] using heps

/-! ## Newton-Schulz at an exactly column-orthogonal matrix -/

/-- Orthonormal columns as a Mathlib matrix identity. -/
theorem transpose_mul_self_of_hasExactColumnGram {k m : Nat} {U : Tensor ℝ [k, m]}
    (hU : HasExactColumnGram U) : (matrixEquiv ℝ k m U)ᵀ * matrixEquiv ℝ k m U = 1 := by
  have h := congrArg (matrixEquiv ℝ m m)
    (show columnGram U = Tensor.eye (α := ℝ) m from hU)
  simpa [columnGram, matrixEquiv_matmul, matrixEquiv_permute_adjacentSwap, matrixEquiv_eye]
    using h

/-- The odd polynomial $p(s)=as+bs^3+cs^5$ that a Newton-Schulz step applies to every singular
value (`columnStep_scale`). -/
def NewtonSchulz.Coeffs.poly (coeffs : NewtonSchulz.Coeffs ℝ) (s : ℝ) : ℝ :=
  coeffs.a * s + coeffs.b * s ^ 3 + coeffs.c * s ^ 5

/-- Over ℝ, if $Q^\mathsf{T}Q=I$, one column step takes $sQ$ to $p(s)Q$, `p` the step's polynomial
(`NewtonSchulz.Coeffs.poly`). -/
theorem columnStep_scale {m n : Nat} (coeffs : NewtonSchulz.Coeffs ℝ) {Q : MatrixTensor ℝ m n}
    (hgram : HasExactColumnGram Q) (s : ℝ) :
    columnStep coeffs (Tensor.scale Q s) = Tensor.scale Q (coeffs.poly s) := by
  have hq := transpose_mul_self_of_hasExactColumnGram hgram
  apply (matrixEquiv ℝ m n).injective
  simp only [columnStep, matrixEquiv_add, matrixEquiv_scale, matrixEquiv_matmul,
    matrixEquiv_permute_adjacentSwap, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, hq,
    Matrix.mul_one, Matrix.mul_add, smul_smul, NewtonSchulz.Coeffs.poly]
  module

/--
Over ℝ, if $Q^\mathsf{T}Q=I$, then one column-oriented Newton-Schulz step returns $(a+b+c)Q$.
-/
theorem columnStep_eq_scale {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs ℝ) (Q : MatrixTensor ℝ m n)
    (hgram : HasExactColumnGram Q) :
    columnStep coeffs Q = Tensor.scale Q (coeffs.a + coeffs.b + coeffs.c) := by
  simpa [NewtonSchulz.Coeffs.poly, scale_one] using columnStep_scale coeffs hgram 1

/--
Over ℝ, if $Q^\mathsf{T}Q=I$ and $a+b+c=1$, then one column-oriented Newton-Schulz step returns $Q$.
-/
theorem columnStep_eq_self {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs ℝ) (Q : MatrixTensor ℝ m n)
    (hgram : HasExactColumnGram Q)
    (hsum : coeffs.a + coeffs.b + coeffs.c = 1) :
    columnStep coeffs Q = Q := by
  rw [columnStep_eq_scale coeffs Q hgram, hsum, scale_one]

/--
Over ℝ, if $Q^\mathsf{T}Q=I$ and $(a+b+c)^2=1$, then one column-oriented Newton-Schulz step
preserves exact column Gram.
-/
theorem columnStep_hasExactColumnGram {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs ℝ) (Q : MatrixTensor ℝ m n)
    (hgram : HasExactColumnGram Q)
    (hsquare : (coeffs.a + coeffs.b + coeffs.c) * (coeffs.a + coeffs.b + coeffs.c) = 1) :
    HasExactColumnGram (columnStep coeffs Q) := by
  rw [columnStep_eq_scale coeffs Q hgram]
  exact HasExactColumnGram.scale Q (coeffs.a + coeffs.b + coeffs.c) hgram hsquare

/--
Over ℝ, if $Q^\mathsf{T}Q=I$, $|(a+b+c)^2-1|\leq\varepsilon$ and $0\leq\varepsilon$, then one
column-oriented Newton-Schulz step has entrywise Gram residual bounded by $\varepsilon$.
-/
theorem columnStep_hasApproxColumnGram {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs ℝ) (Q : MatrixTensor ℝ m n) (eps : ℝ)
    (hgram : HasExactColumnGram Q)
    (herr :
      Algebraic.abs
        ((coeffs.a + coeffs.b + coeffs.c) * (coeffs.a + coeffs.b + coeffs.c) - 1) ≤ eps)
    (heps : 0 ≤ eps) :
    HasApproxColumnGram eps (columnStep coeffs Q) := by
  rw [columnStep_eq_scale coeffs Q hgram]
  exact HasExactColumnGram.hasApproxColumnGram_scale
    Q (coeffs.a + coeffs.b + coeffs.c) eps hgram herr heps

/--
Over ℝ, if $Q^\mathsf{T}Q=I$ and $a+b+c=1$, then $Q$ is a fixed point of the Newton-Schulz step, in
the row form as in the column form.
-/
theorem NewtonSchulz.fixedPoint_of_sum_eq_one {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs ℝ) (Q : MatrixTensor ℝ m n)
    (hgram : HasExactColumnGram Q)
    (hsum : coeffs.a + coeffs.b + coeffs.c = 1) :
    NewtonSchulz.FixedPoint coeffs Q := by
  unfold NewtonSchulz.FixedPoint
  by_cases h : m ≤ n
  · simp only [h, ↓reduceIte]
    rw [rowStep_eq_columnStep]
    exact columnStep_eq_self coeffs Q hgram hsum
  · simp only [h, ↓reduceIte]
    exact columnStep_eq_self coeffs Q hgram hsum

/--
For real coefficients with $a+b+c=1$, exact column Gram alone satisfies the success predicate of
`optim.Muon.NewtonSchulz.fixedPointChecked`.
-/
theorem NewtonSchulz.fixedPointChecked_success {m n : Nat}
    (coeffs : NewtonSchulz.Coeffs ℝ) (steps : Nat) (buffer : MatrixTensor ℝ m n)
    (hgram : HasExactColumnGram buffer)
    (hsum : coeffs.a + coeffs.b + coeffs.c = 1) :
    (NewtonSchulz.fixedPointChecked
      (α := ℝ) (m := m) (n := n) coeffs steps).Success buffer :=
  ⟨hgram, NewtonSchulz.fixedPoint_of_sum_eq_one coeffs buffer hgram hsum⟩

/-! ## QR certificates -/

/--
The QR orthogonalizer satisfies the exact Muon direction contract whenever the QR pivots of the
input buffer are positive.
-/
theorem QR.exactOrthogonalizesBuffer {m n : Nat}
    (buffer : MatrixTensor ℝ m n)
    (hpivots : HasPositivePivots buffer) :
    ExactOrthogonalizesBuffer (orthogonalizer (m := m) (n := n)) buffer := by
  change columnGram (Tensor.qr buffer .sameShape).q = Tensor.eye (α := ℝ) n
  apply ext_get2
  intro i j
  rw [get2_columnGram, get2_eye]
  exact Factorization.qrQ_orthonormal buffer hpivots i j

/-- QR packaged as a checked exact Muon backend, with positive pivots as the success predicate. -/
noncomputable def QR.checked {m n : Nat} :
    CheckedExactOrthogonalizer ℝ m n :=
  { orthogonalizer := orthogonalizer (m := m) (n := n)
    Success := HasPositivePivots
    certified := fun buffer hpivots =>
      exactOrthogonalizesBuffer buffer hpivots }

/--
If the fresh momentum buffer has positive QR pivots, the Muon update with the QR backend has an
exact certified step.
-/
theorem QR.exists_exactCertifiedStep {m n : Nat}
    (lr momentum : ℝ) (momentumBuffer parameters gradients : MatrixTensor ℝ m n)
    (hpivots :
      HasPositivePivots
        (update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .custom (orthogonalizer (m := m) (n := n)) } :
            State ℝ (.dim m (.dim n .scalar)))
          parameters gradients).state.momentumBuffer) :
    ∃ direction : MatrixTensor ℝ m n,
      ExactCertifiedStep
        ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
           backend := .custom (orthogonalizer (m := m) (n := n)) } :
          State ℝ (.dim m (.dim n .scalar)))
        parameters gradients direction := by
  exact exactCertifiedStep_of_success
    (backend := checked (m := m) (n := n))
    (lr := lr) (momentum := momentum) (momentumBuffer := momentumBuffer)
    (parameters := parameters) (gradients := gradients)
    hpivots

end optim.Muon

end TorchLean
