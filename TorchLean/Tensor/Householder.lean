/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context
public import TorchLean.Tensor.OfFn
public import TorchLean.Tensor.LinearAlgebra.Identity
public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Factorization

/-!
# Householder QR

`householderQ A` runs Householder QR on a square matrix, at most one reflection per column, and
returns the accumulated orthogonal factor with column `j` multiplied by the sign of the `j`-th
diagonal entry of the triangular factor, so that the corrected triangular factor has a
nonnegative diagonal. What is proved is that over `ℝ` the result is orthogonal for every input
(`Tensor.householderQ_orthogonal`): a column that is already zero below the diagonal is passed
over, so rank-deficient matrices still get an orthogonal factor, which Gram-Schmidt does not give.
That the two factors multiply back to `A` is not proved here, nor that for an invertible `A` the
result is the factor Gram-Schmidt computes (`(Tensor.qr A).q`). Norms divide the entries by
the largest magnitude before squaring them, as LAPACK's `nrm2` does (`Factorization.normFn`, the
norm Gram-Schmidt also uses); what that does in floating point is not proved, and squares of small
entries can still underflow. SOAP refreshes
its eigenbasis estimates with it (`TorchLean.SOAP`). On CUDA the backend computes LAPACK's
Householder QR and applies the same sign correction; that the two agree is tested, not proved.
-/

@[expose] public section

open TorchLean
open FloatLib.Numerics (MathFunctions)

namespace TorchLean.Context
variable {α : Type} [Context α]

/-- `-1` for a negative scalar and `1` otherwise. -/
def signNonzero (x : α) : α := if Context.isGreater 0 x then -1 else 1

end TorchLean.Context

namespace TorchLean.Tensor
variable {α : Type} [TorchLean.Storage α] [Context α]

/-- One Householder step at column `k` of the pair `(Q, R)`: the reflection $H=I-2uu^\mathsf{T}$,
with `u` the unit vector that sends column `k` of `R` to a multiple of $e_k$ below the diagonal,
applied as `Q ← Q H` and `R ← H R`. A column that is already zero there is left alone. The column
is divided by its norm before the reflector `v` is formed, so its entries are at most one and
`v k = y k ± 1` cannot overflow; over `ℝ` this leaves `u` unchanged. -/
def householderStep {n : ℕ} (k : Fin n) (QR : Tensor α [n, n] × Tensor α [n, n]) :
    Tensor α [n, n] × Tensor α [n, n] :=
  let x : Fin n → α := fun i => if k ≤ i then get2 QR.2 i k else 0
  let norm := Factorization.normFn x
  if Context.isGreater norm 0 then
    let y : Fin n → α := fun i => x i / norm
    let v : Fin n → α := fun i => if i = k then y i + Context.signNonzero (y k) else y i
    let length := Factorization.normFn v
    let u : Tensor α [n] := Tensor.ofFn fun i => v i / length
    let Qu := Tensor.contract QR.1 u _ _ [n] .matvec
    let uR := Tensor.contract u QR.2 _ _ [n] .vecmat
    (Tensor.ofCoordFn fun (i, j, _) => get2 QR.1 i j - 2 * (Qu.getScalar i * u.getScalar j),
      Tensor.ofCoordFn fun (i, j, _) => get2 QR.2 i j - 2 * (u.getScalar i * uR.getScalar j))
  else QR

/-- The orthogonal factor of a Householder QR factorization of `A`, with column `j` multiplied by
the sign of the triangular factor's `j`-th diagonal entry. -/
def householderQ {n : ℕ} (A : Tensor α [n, n]) : Tensor α [n, n] :=
  let QR := (List.finRange n).foldl (fun QR k => householderStep k QR) (Tensor.eye n, A)
  Tensor.ofCoordFn fun (i, j, _) => get2 QR.1 i j * Context.signNonzero (get2 QR.2 j j)

end TorchLean.Tensor
