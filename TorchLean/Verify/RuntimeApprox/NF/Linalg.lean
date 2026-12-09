/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.NF.Sum
public import TorchLean.Tensor.ConcatSlice
public import TorchLean.Tensor.AdjacentSwap
public import TorchLean.Tensor.Contract

/-!
# NF Linear Algebra

Forward-error bounds in the noncomputable rounded-real NF model for the sum-of-products patterns
of linear layers and matrix multiplication. They extend the scalar and elementwise bounds of the
modules under `TorchLean/Verify/RuntimeApprox/`.

The dot-product budget `NF.dotBound` is the rounded-sum bound of `NF/Sum.lean` over rounded
products, and tensor-level wrappers turn it into `ApproxTensor` theorems. Each dot product rounds
every multiplication and addition separately, in increasing index order, so a native GEMM or fused
multiply-add kernel that reorders or fuses these steps needs its own bound.
-/

@[expose] public section


namespace TorchLean

open TorchLean.Tensor
open Robustness

noncomputable section

section

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

-- ---------------------------------------------------------------------------
-- Exact shape ops preserve approximation (`permute`)
-- ---------------------------------------------------------------------------

/-- Permuting the axes keeps the approximation budget at every scalar: each output entry copies an
input entry. -/
theorem ApproxTensor.permute {α : Type} [Storage α] {toSpec : α → ℝ} {shape out : Shape}
    {σ : Equiv.Perm (Fin shape.rank)} {hout : out = shape.permute σ} {xS : Tensor ℝ shape}
    {xR : Tensor α shape} {eps : ℝ} (hx : ApproxTensor (toSpec := toSpec) xS xR eps) :
    ApproxTensor (toSpec := toSpec) (Tensor.permute xS σ out hout) (Tensor.permute xR σ out hout)
      eps :=
  approxTensor_of_forall (eps_nonneg hx) fun index => by
    simpa only [Tensor.permute_apply] using hx.abs_sub_le _

-- ---------------------------------------------------------------------------
-- Dot-product (sum of products) bound over a list of indices
-- ---------------------------------------------------------------------------

/--
Accumulated error budget for the sequential dot product over `List.finRange n`, from an exact
zero: the `productFoldError` of the rounded products `aR k * bR k` with the factor errors `epsa`
and `epsb` at every index. Each index adds `NF.productError` for its product and half an ULP for
the accumulation.
-/
def NF.dotBound {n : Nat} (epsa epsb : ℝ) (aR bR : Fin n → R) : ℝ :=
  productFoldError (β := β) (fexp := fexp) (rnd := rnd) (List.finRange n) aR bR
    (fun _ => epsa) (fun _ => epsb)

/-- The rounded dot product over `List.finRange n` is within `dotBound` of the real one. -/
private theorem NF.approx_dot_finRange {n : Nat}
    {aS bS : Fin n → ℝ} {aR bR : Fin n → R} {epsa epsb : ℝ}
    (ha : ∀ k, abs (NF.toReal (aR k) - aS k) ≤ epsa)
    (hb : ∀ k, abs (NF.toReal (bR k) - bS k) ≤ epsb) :
    abs
        (NF.toReal
            ((List.finRange n).foldl (fun acc k => acc + aR k * bR k) (0 : R)) -
          (List.finRange n).foldl (fun acc k => acc + aS k * bS k) (0 : ℝ)) ≤
      dotBound (β := β) (fexp := fexp) (rnd := rnd) epsa epsb aR bR :=
  approx_product_fold (β := β) (fexp := fexp) (rnd := rnd) (List.finRange n) aS bS aR bR _ _
    (fun k _ => ha k) (fun k _ => hb k)

-- ---------------------------------------------------------------------------
-- Matrix-vector multiply
-- ---------------------------------------------------------------------------

/--
Per-output bound tensor for the matrix-vector contraction.

Entry `i` is a dot-product bound for row `i` of `A` dotted with `v`, using `dotBound`.
-/
def NF.matvecBoundTensor {m n : Nat} (epsA epsV : ℝ)
    (A : Tensor R [m, n]) (v : Tensor R [n]) :
    Tensor ℝ [m] :=
  Tensor.stackLeading (fun i =>
    Tensor.scalar (dotBound (β := β) (fexp := fexp) (rnd := rnd) (n := n) epsA epsV
      (fun k => Tensor.get2 A i k)
      (fun k => Tensor.getScalar v k)))

/--
Forward approximation bound for matrix-vector multiplication.

If `AR` and `vR` approximate `AS` and `vS` within `epsA` and `epsV`, then their contraction
approximates the exact one within `Tensor.maxAbs (matvecBoundTensor epsA epsV AR vR)`.
-/
theorem ApproxTensor.matvec {m n : Nat} :
    ∀ {AS : Tensor ℝ [m, n]} {vS : Tensor ℝ [n]}
      {AR : Tensor R [m, n]} {vR : Tensor R [n]}
      {epsA epsV : ℝ},
      ApproxTensor (α := R) (toSpec := NF.toReal) AS AR epsA →
      ApproxTensor (α := R) (toSpec := NF.toReal) vS vR epsV →
        ApproxTensor (α := R) (toSpec := NF.toReal)
          (Tensor.contract AS vS _ _ [m] .matvec)
          (Tensor.contract AR vR _ _ [m] .matvec)
          (Tensor.maxAbs (NF.matvecBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
            (m := m) (n := n) epsA epsV AR vR)) := by
  intro AS vS AR vR epsA epsV hA hv
  let bnd : Tensor ℝ [m] :=
    NF.matvecBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
      (m := m) (n := n) epsA epsV AR vR
  let B : ℝ := Tensor.maxAbs bnd
  have hB_nonneg : 0 ≤ B := by
    simpa [B] using Tensor.maxAbs_nonneg (t := bnd)
  refine approxTensor_dim_of_forall hB_nonneg ?_
  intro i
  apply (approxTensor_scalar_iff (α := R)
    (toSpec := NF.toReal)).2
  have hAik : ∀ k : Fin n,
      abs (NF.toReal (Tensor.get2 AR i k) -
        Tensor.get2 AS i k) ≤ epsA := by
    intro k
    simpa only [Tensor.get2_eq_apply] using hA.abs_sub_le (i, k, PUnit.unit)
  have hvk : ∀ k : Fin n,
      abs (NF.toReal (vR.getScalar k) -
        vS.getScalar k) ≤ epsV := by
    intro k
    simpa only [Tensor.getScalar_eq_apply] using hv.abs_sub_le (k, PUnit.unit)
  have hdot :=
    NF.approx_dot_finRange (β := β) (fexp := fexp) (rnd := rnd) (n := n)
      (aS := fun k => Tensor.get2 AS i k)
      (bS := fun k => vS.getScalar k)
      (aR := fun k => Tensor.get2 AR i k)
      (bR := fun k => vR.getScalar k)
      (epsa := epsA) (epsb := epsV) hAik hvk
  have hEntryAbs :
      abs (NF.dotBound (β := β) (fexp := fexp) (rnd := rnd) (n := n) epsA epsV
        (fun k => Tensor.get2 AR i k)
        (fun k => vR.getScalar k)) ≤ B := by
    simpa [bnd, NF.matvecBoundTensor, NF.dotBound, B,
      Tensor.maxAbs_dim, Tensor.maxAbs_scalar_of_nonneg, Numerics.MathFunctions.abs] using
      Tensor.maxAbs_unstack_le (t := bnd) i
  have hOutput := hdot.trans ((le_abs_self _).trans hEntryAbs)
  rw [← Tensor.getScalar_contract_matvec AR vR i, ← Tensor.getScalar_contract_matvec AS vS i]
    at hOutput
  change abs
    (NF.toReal
        ((Tensor.contract AR vR _ _ [m] .matvec).unstack i).item -
      ((Tensor.contract AS vS _ _ [m] .matvec).unstack i).item) ≤ B
  exact hOutput

-- ---------------------------------------------------------------------------
-- Matrix-matrix multiply
-- ---------------------------------------------------------------------------

/--
Per-entry bound tensor for `Tensor.matmul`.

Entry `(i,j)` is a dot-product bound for row `i` of `A` dotted with column `j` of `B`, using
`dotBound`.
-/
def NF.matmulBoundTensor {m n p : Nat} (epsA epsB : ℝ)
    (A : Tensor R [m, n]) (B : Tensor R [n, p]) :
    Tensor ℝ [m, p] :=
  Tensor.stackLeading (fun i =>
    Tensor.stackLeading (fun j =>
      Tensor.scalar (dotBound (β := β) (fexp := fexp) (rnd := rnd) (n := n) epsA epsB
        (fun k => Tensor.get2 A i k)
        (fun k => Tensor.get2 B k j))))

/--
Forward approximation bound for matrix-matrix multiplication.

If `AR` and `BR` approximate `AS` and `BS` within `epsA` and `epsB`, then `Tensor.matmul AR BR`
approximates `Tensor.matmul AS BS` within `Tensor.maxAbs (matmulBoundTensor epsA epsB AR BR)`.
-/
theorem ApproxTensor.matmul {m n p : Nat} :
    ∀ {AS : Tensor ℝ [m, n]} {BS : Tensor ℝ [n, p]}
      {AR : Tensor R [m, n]} {BR : Tensor R [n, p]}
      {epsA epsB : ℝ},
      ApproxTensor (α := R) (toSpec := NF.toReal) AS AR epsA →
      ApproxTensor (α := R) (toSpec := NF.toReal) BS BR epsB →
        ApproxTensor (α := R) (toSpec := NF.toReal)
          (Tensor.matmul (α := ℝ) AS BS)
          (Tensor.matmul (α := R) AR BR)
          (Tensor.maxAbs (NF.matmulBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
            (m := m) (n := n) (p := p) epsA epsB AR BR)) := by
  intro AS BS AR BR epsA epsB hA hB
  let bnd : Tensor ℝ [m, p] :=
    NF.matmulBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
      (m := m) (n := n) (p := p) epsA epsB AR BR
  let B : ℝ := Tensor.maxAbs bnd
  have hB_nonneg : 0 ≤ B := by
    simpa [B] using Tensor.maxAbs_nonneg (t := bnd)
  refine approxTensor_dim_of_forall hB_nonneg ?_
  intro i
  refine approxTensor_dim_of_forall hB_nonneg ?_
  intro j
  apply (approxTensor_scalar_iff (α := R)
    (toSpec := NF.toReal)).2
  have hAik : ∀ k : Fin n,
      abs (NF.toReal (Tensor.get2 AR i k) -
        Tensor.get2 AS i k) ≤ epsA := by
    intro k
    simpa only [Tensor.get2_eq_apply] using hA.abs_sub_le (i, k, PUnit.unit)
  have hBkj : ∀ k : Fin n,
      abs (NF.toReal (Tensor.get2 BR k j) -
        Tensor.get2 BS k j) ≤ epsB := by
    intro k
    simpa only [Tensor.get2_eq_apply] using hB.abs_sub_le (k, j, PUnit.unit)
  have hdot :=
    NF.approx_dot_finRange (β := β) (fexp := fexp) (rnd := rnd) (n := n)
      (aS := fun k => Tensor.get2 AS i k)
      (bS := fun k => Tensor.get2 BS k j)
      (aR := fun k => Tensor.get2 AR i k)
      (bR := fun k => Tensor.get2 BR k j)
      (epsa := epsA) (epsb := epsB) hAik hBkj
  have hEntryNorm :
      Tensor.maxAbs ((bnd.unstack i).unstack j) ≤ B :=
    le_trans (Tensor.maxAbs_unstack_le (t := bnd.unstack i) j)
      (Tensor.maxAbs_unstack_le (t := bnd) i)
  have hEntryAbs :
      abs (NF.dotBound (β := β) (fexp := fexp) (rnd := rnd) (n := n) epsA epsB
        (fun k => Tensor.get2 AR i k)
        (fun k => Tensor.get2 BR k j)) ≤ B := by
    simpa [bnd, NF.matmulBoundTensor, NF.dotBound, B,
      Tensor.maxAbs_dim, Tensor.maxAbs_scalar_of_nonneg, Numerics.MathFunctions.abs]
      using hEntryNorm
  have hOutput := hdot.trans ((le_abs_self _).trans hEntryAbs)
  rw [← Tensor.get2_matmul AR BR i j, ← Tensor.get2_matmul AS BS i j] at hOutput
  change abs
    (NF.toReal
        (((Tensor.matmul (α := R) AR BR).unstack i).unstack j).item -
      (((Tensor.matmul (α := ℝ) AS BS).unstack i).unstack j).item) ≤ B
  simpa only [Tensor.item, Tensor.unstack_apply, Tensor.get2_eq_apply] using hOutput

end

end
end TorchLean
