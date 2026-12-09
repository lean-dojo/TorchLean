/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Factorization
public import TorchLean.Tensor.LinearAlgebra.Identity
public import TorchLean.Tensor.Reduce.Fold

/-!
# Public Tensor Linear Algebra

QR on the canonical tensor type (`Tensor.qr`), in two shape modes (`Tensor.QRMode`). The identity
matrix `Tensor.eye` is declared in `TorchLean.Tensor.LinearAlgebra.Identity`, and
`Tensor.cholesky` and `Tensor.solveRidge` sit with their recurrences in
`TorchLean.Tensor.Factorization`.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.Factorization

variable {α : Type} [Storage α] [Context α] {m n : Nat}

/-- The zero-filled rows of `R`: at every scalar type, every `R` column of `gramSchmidtFn A` is zero
at the rows from the size of the basis on. -/
theorem gramSchmidtFn_rcols_eq_zero (A : Fin m → Fin n → α) {c : Fin n → α}
    (hc : c ∈ (gramSchmidtFn A).rcols) {k : Fin n}
    (hk : (gramSchmidtFn A).qs.length ≤ k.val) : c k = 0 := by
  have step : ∀ (st : GramSchmidtState m n α) (j : Fin n),
      (∀ c ∈ st.rcols, ∀ k : Fin n, st.qs.length ≤ k.val → c k = 0) →
      ∀ c ∈ st.rcols ++ [rStep A st.qs j], ∀ k : Fin n,
        (qNext A st.qs j).length ≤ k.val → c k = 0 := by
    intro st j h c hc k hk
    have hlen : st.qs.length ≤ (qNext A st.qs j).length := by
      unfold qNext; split <;> simp
    rcases List.mem_append.mp hc with hc | hc
    · exact h c hc k (hlen.trans hk)
    · rw [List.mem_singleton.mp hc]
      have h1 : ¬ k.val < st.qs.length := by omega
      have h2 : ¬ (k.val == st.qs.length && GramSchmidt.isColumnAccepted A st.qs j) = true := by
        rw [Bool.and_eq_true, beq_iff_eq]
        rintro ⟨hkq, he⟩
        simp [qNext, he] at hk
        omega
      simp only [rStep]
      rw [ite_eq_right h1, ite_eq_right h2]
  suffices h : ∀ (cols : List (Fin n)) (st : GramSchmidtState m n α),
      (∀ c ∈ st.rcols, ∀ k : Fin n, st.qs.length ≤ k.val → c k = 0) →
      ∀ c ∈ (cols.foldl (fun (st : GramSchmidtState m n α) j =>
          { qs := qNext A st.qs j, rcols := st.rcols ++ [rStep A st.qs j] }) st).rcols,
        ∀ k : Fin n, (cols.foldl (fun (st : GramSchmidtState m n α) j =>
          { qs := qNext A st.qs j, rcols := st.rcols ++ [rStep A st.qs j] }) st).qs.length
            ≤ k.val → c k = 0 from
    h _ _ (by simp) c hc k hk
  intro cols
  induction cols with
  | nil => exact fun _ h => h
  | cons j cols ih => exact fun st h => ih _ (step st j h)

end TorchLean.Factorization

namespace TorchLean.Tensor

/-- The shapes of a QR result of an `m × n` matrix: how many basis columns `Q` has, which is also
the number of rows of `R`. -/
inductive QRMode where
  /-- `min m n` basis columns, the reduced shapes `[m, min m n]` and `[min m n, n]` of NumPy's and
  PyTorch's `qr(mode="reduced")`. -/
  | reduced
  /-- One basis column per input column: `Q` has the input's shape `[m, n]` and `R` is `[n, n]`.
  The exact Gram–Schmidt theory and Muon's QR orthogonalizer use these shapes. -/
  | sameShape
deriving DecidableEq, Repr

/-- The number of basis columns of a QR result of an `m × n` matrix in `mode`, reducible so that
`.sameShape` widths are `n` to instance-level unification. -/
abbrev QRMode.width : QRMode → Nat → Nat → Nat
  | .reduced, m, n => min m n
  | .sameShape, _, n => n

/-- No mode has more basis columns than the input has columns. -/
theorem QRMode.width_le_right (mode : QRMode) (m n : Nat) : mode.width m n ≤ n := by
  cases mode
  · exact Nat.min_le_right m n
  · exact Nat.le_refl n

/-- The QR factors of an `m × n` matrix in `mode`, of width `mode.width m n`. -/
structure QRFactors (α : Type) [TorchLean.Storage α] (m n : Nat) (mode : QRMode) where
  /-- The basis columns, then zero columns. -/
  q : Tensor α [m, mode.width m n]
  /-- One coefficient column per input column, upper trapezoidal. -/
  r : Tensor α [mode.width m n, n]
deriving Repr

/--
Compute a QR factorization with classical Gram–Schmidt, by the recurrence
`Factorization.gramSchmidtFn`, in the shapes of `mode`: by default the NumPy/PyTorch reduced shapes
`q : Tensor α [m, min m n]` and `r : Tensor α [min m n, n]`, and with `.sameShape`
`q : Tensor α [m, n]` and `r : Tensor α [n, n]`.

Every mode runs the same recurrence, which builds at most `min m n` basis columns; the factors are
written from it at their own shapes. Rank deficiency is filled with zeros: a column whose residual
norm is not positive, a NaN norm included, takes no basis column, and a later independent column
can enter the basis. The columns of `q` after the basis are zero (`get2_qr_q_of_length_le`), not
completed to an orthonormal set, and so are the rows of `r` (`get2_qr_r_of_length_le`). The
reconstruction and orthonormality theorems (`Factorization.qr_reconstruction`,
`Factorization.qrQ_orthonormal`) are stated over `ℝ` at `.sameShape` and assume positive diagonal
pivots.
-/
def qr {α : Type} [TorchLean.Storage α] [Context α] {m n : Nat}
    (matrix : Tensor α [m, n]) (mode : QRMode := .reduced) : QRFactors α m n mode :=
  let st := Factorization.gramSchmidtFn (get2 matrix)
  { q := Tensor.ofCoordFn fun (row, column, _) => (st.qs.getD column.val fun _ => 0) row
    r := Tensor.ofCoordFn fun (row, column, _) =>
      (st.rcols.getD column.val fun _ => 0)
        ⟨row.val, lt_of_lt_of_le row.isLt (mode.width_le_right m n)⟩ }

section
variable {α : Type} [TorchLean.Storage α] [Context α] {m n : Nat}

/-- An entry of `q` is the basis column of its index at its row, zero after the basis. -/
theorem get2_qr_q (matrix : Tensor α [m, n]) (mode : QRMode) (row : Fin m)
    (column : Fin (mode.width m n)) :
    get2 (qr matrix mode).q row column
      = ((Factorization.gramSchmidtFn (get2 matrix)).qs.getD column.val fun _ => 0) row :=
  get2_repOfCoordFn _ row column

/-- An entry of `r` is the coefficient column of its column at its row. -/
theorem get2_qr_r (matrix : Tensor α [m, n]) (mode : QRMode) (row : Fin (mode.width m n))
    (column : Fin n) :
    get2 (qr matrix mode).r row column
      = ((Factorization.gramSchmidtFn (get2 matrix)).rcols.getD column.val fun _ => 0)
          ⟨row.val, lt_of_lt_of_le row.isLt (mode.width_le_right m n)⟩ :=
  get2_repOfCoordFn _ row column

/-- The zero-filled case: the columns of `q` after the basis columns are zero, in every mode. -/
theorem get2_qr_q_of_length_le (matrix : Tensor α [m, n]) (mode : QRMode) (row : Fin m)
    {column : Fin (mode.width m n)}
    (h : (Factorization.gramSchmidtFn (get2 matrix)).qs.length ≤ column.val) :
    get2 (qr matrix mode).q row column = 0 := by
  rw [get2_qr_q, List.getD_eq_getElem?_getD, List.getElem?_eq_none h, Option.getD_none]

/-- The zero-filled case: the rows of `r` from the number of basis columns on are zero, in every
mode. -/
theorem get2_qr_r_of_length_le (matrix : Tensor α [m, n]) (mode : QRMode)
    {row : Fin (mode.width m n)} (column : Fin n)
    (h : (Factorization.gramSchmidtFn (get2 matrix)).qs.length ≤ row.val) :
    get2 (qr matrix mode).r row column = 0 := by
  rw [get2_qr_r, List.getD_eq_getElem?_getD]
  cases hc : (Factorization.gramSchmidtFn (get2 matrix)).rcols[column.val]? with
  | none => rfl
  | some c => exact Factorization.gramSchmidtFn_rcols_eq_zero _ (List.mem_of_getElem? hc) h

end

end TorchLean.Tensor
