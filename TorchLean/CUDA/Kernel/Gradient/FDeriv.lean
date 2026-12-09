/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Gradient
public import TorchLean.CUDA.Kernel.Tangent.FDeriv
public import Mathlib.Analysis.Calculus.FDeriv.WithLp
public import Mathlib.Analysis.InnerProductSpace.Adjoint

/-!
# Gradient kernels compute adjoint derivatives

Over the reals, the gradient kernel `Expr.gradient k j n e` computes the adjoint of the
derivative of the outputs of `e` in input `j`. A selection `coord` assigns to some entries `i` of
inputs `o` a coordinate `coord o i = some c` of a vector `θ` of `EuclideanSpace ℝ ι`; those entries
move with `θ` and the others keep the values `x` (`withCoords x coord θ`). We collect the `n`
outputs in a vector `F θ` of `EuclideanSpace ℝ (Fin n)`. Suppose every output evaluation at `θ₀`
is regular, and the gradient kernel reads the inputs at `θ₀` and the cotangent `cot` as operand
`k`. Then `F` is differentiable at `θ₀`, and for every coordinate `c` that moves exactly entry `a`
of input `j`, entry `a` of the gradient kernel of input `j` is entry `c` of the adjoint of
`fderiv ℝ F θ₀` applied to `cot` (`Expr.gradient_eq_adjoint_withCoords`;
`Expr.exists_gradient_eq_adjoint_withCoords` proves that such an `F` exists).

Two selections are instances. Moving the first `m` entries of one input `j` (`inputCoord`,
`withInput x j θ`) gives `Expr.gradient_eq_adjoint`, and moving the first `m o` entries of every
input `o < k` with block `o` of a vector of `EuclideanSpace ℝ (Σ o : Fin k, Fin (m o).toNat)`
(`inputsCoord`, `withInputs x θ`) gives `Expr.gradient_eq_adjoint_withInputs`, each with its
`exists_` form.

The proof applies `Expr.hasFDerivAt_evalAt_tangent` to each output, with the coordinate
projections as the derivatives of the moved entries. The seeded tangent of output `i` at address
`a` is the derivative of output `i` applied to the basis vector of coordinate `c`, and the fold of
the gradient kernel is the inner product with the cotangent that gives the adjoint.
-/

@[expose] public section

open Filter hiding pure_bind
open Topology

namespace TorchLean.Kernel

/-- The inputs `x` with every entry `i` of input `o` that `coord` assigns a coordinate `c`
replaced by entry `c` of the vector `θ`. -/
def withCoords (x : Nat → UInt64 → ℝ) {ι : Type} (coord : Nat → UInt64 → Option ι)
    (θ : EuclideanSpace ℝ ι) : Nat → UInt64 → ℝ :=
  fun o i => match coord o i with
    | some c => θ c
    | none => x o i

/-- The selection of the first `m` entries of input `j`, entry `i` at coordinate `i`. -/
def inputCoord (j : Nat) (m : UInt64) (o : Nat) (i : UInt64) : Option (Fin m.toNat) :=
  if h : o = j ∧ i.toNat < m.toNat then some ⟨i.toNat, h.2⟩ else none

/-- The selection of the first `m o` entries of every input `o < k`, entry `i` of input `o` at
coordinate `⟨o, i⟩`. -/
def inputsCoord {k : Nat} (m : Fin k → UInt64) (o : Nat) (i : UInt64) :
    Option (Σ o : Fin k, Fin (m o).toNat) :=
  if ho : o < k then
    if hi : i.toNat < (m ⟨o, ho⟩).toNat then some ⟨⟨o, ho⟩, ⟨i.toNat, hi⟩⟩ else none
  else none

/-- The inputs `x` with the first `m` entries of input `j` replaced by the vector `θ`. -/
def withInput (x : Nat → UInt64 → ℝ) (j : Nat) {m : UInt64}
    (θ : EuclideanSpace ℝ (Fin m.toNat)) : Nat → UInt64 → ℝ :=
  withCoords x (inputCoord j m) θ

/-- The inputs `x` with the first `m o` entries of input `o` replaced by block `o` of the vector
`θ`, for every input `o < k`. -/
def withInputs (x : Nat → UInt64 → ℝ) {k : Nat} {m : Fin k → UInt64}
    (θ : EuclideanSpace ℝ (Σ o : Fin k, Fin (m o).toNat)) : Nat → UInt64 → ℝ :=
  withCoords x (inputsCoord m) θ

/-- Coordinate `a` of `inputCoord j m` moves exactly entry `a` of input `j`. -/
theorem inputCoord_eq_some {j : Nat} {m : UInt64} (a : Fin m.toNat) (o : Nat) (i : UInt64) :
    inputCoord j m o i = some a ↔ o = j ∧ i = a.val.toUInt64 := by
  have ha : (a.val.toUInt64).toNat = a.val := by
    rw [Nat.toUInt64_eq]
    exact UInt64.toNat_ofNat_of_lt' (lt_trans a.isLt m.toNat_lt_size)
  unfold inputCoord
  by_cases h : o = j ∧ i.toNat < m.toNat
  · rw [dite_eq_left h, Option.some.injEq, Fin.ext_iff]
    show i.toNat = a.val ↔ _
    exact ⟨fun hi => ⟨h.1, UInt64.toNat_inj.mp (hi.trans ha.symm)⟩, fun ⟨_, hi⟩ => hi ▸ ha⟩
  · rw [dite_eq_right h]
    refine ⟨fun h => (nomatch h), ?_⟩
    rintro ⟨rfl, rfl⟩
    exact (h ⟨rfl, by rw [ha]; exact a.isLt⟩).elim

/-- Coordinate `⟨j, a⟩` of `inputsCoord m` moves exactly entry `a` of input `j`. -/
theorem inputsCoord_eq_some {k : Nat} {m : Fin k → UInt64} (j : Fin k) (a : Fin (m j).toNat)
    (o : Nat) (i : UInt64) :
    inputsCoord m o i = some ⟨j, a⟩ ↔ o = j ∧ i = a.val.toUInt64 := by
  have ha : (a.val.toUInt64).toNat = a.val := by
    rw [Nat.toUInt64_eq]
    exact UInt64.toNat_ofNat_of_lt' (lt_trans a.isLt (m j).toNat_lt_size)
  unfold inputsCoord
  by_cases ho : o < k
  · rw [dite_eq_left ho]
    by_cases hi : i.toNat < (m ⟨o, ho⟩).toNat
    · rw [dite_eq_left hi, Option.some.injEq]
      constructor
      · intro h
        have h₁ : o = j.val := congrArg (fun p : Σ o : Fin k, Fin (m o).toNat => p.1.val) h
        have h₂ : i.toNat = a.val :=
          congrArg (fun p : Σ o : Fin k, Fin (m o).toNat => p.2.val) h
        exact ⟨h₁, UInt64.toNat_inj.mp (h₂.trans ha.symm)⟩
      · rintro ⟨rfl, rfl⟩
        exact Sigma.ext (Fin.ext rfl) (heq_of_eq (Fin.ext ha))
    · rw [dite_eq_right hi]
      refine ⟨fun h => (nomatch h), ?_⟩
      rintro ⟨rfl, rfl⟩
      exact (hi (by rw [ha]; exact a.isLt)).elim
  · rw [dite_eq_right ho]
    refine ⟨fun h => (nomatch h), ?_⟩
    rintro ⟨rfl, -⟩
    exact (ho j.isLt).elim

namespace Expr

/-- The derivative in `θ` of entry `i` of input `o` of `withCoords x coord θ`. -/
private noncomputable def coordDeriv {ι : Type} (coord : Nat → UInt64 → Option ι)
    (o : Nat) (i : UInt64) : EuclideanSpace ℝ ι →L[ℝ] ℝ :=
  match coord o i with
  | some c => EuclideanSpace.proj c
  | none => 0

private theorem hasFDerivAt_withCoords (x : Nat → UInt64 → ℝ) {ι : Type} [Fintype ι]
    (coord : Nat → UInt64 → Option ι) (θ₀ : EuclideanSpace ℝ ι) (o : Nat) (i : UInt64) :
    HasFDerivAt (fun θ => withCoords x coord θ o i) (coordDeriv coord o i) θ₀ := by
  unfold withCoords coordDeriv
  cases coord o i with
  | some c => exact PiLp.hasFDerivAt_apply 2 θ₀ c
  | none => exact hasFDerivAt_const _ _

private theorem coordDeriv_single {ι : Type} [DecidableEq ι]
    (coord : Nat → UInt64 → Option ι) (c : ι) (o : Nat) (i : UInt64) :
    coordDeriv coord o i (EuclideanSpace.single c 1) = if coord o i = some c then 1 else 0 := by
  unfold coordDeriv
  cases coord o i with
  | some c' => simp only [EuclideanSpace.coe_proj, PiLp.single_apply, Option.some.injEq]
  | none => simp only [IsZeroApply.zero_apply, reduceCtorEq, ↓reduceIte]

/-- A fold over `p` steps that adds `g r` at step `r` computes, from zero, the sum of `g` over the
first `p` steps. -/
theorem iterate_eq_sum {step : UInt64 → ℝ → Except Error ℝ} {g : Nat → ℝ} :
    ∀ p : Nat, (∀ r < p, ∀ acc, step r.toUInt64 acc = .ok (acc + g r)) →
      iterate step p 0 0 = .ok (∑ r ∈ Finset.range p, g r)
  | 0, _ => by simp only [iterate, Finset.sum_range_zero]
  | p + 1, h => by
      rw [iterate_succ, iterate_eq_sum p fun r hr => h r (by omega), Finset.sum_range_succ]
      refine except_bind_eq_ok.mpr ⟨_, rfl, ?_⟩
      rw [UInt64.zero_add, h p (by omega)]

/-- Over the reals, let the entries that `coord` selects move with `θ`, the other entries `x`
fixed, and let `F θ` be the vector of the `n` outputs of `e` near `θ₀`. If `read` succeeds only
below operand `k`, every output evaluation at `θ₀` is regular and the reader `R` of the gradient
kernels agrees with the inputs at `θ₀` and reads the cotangent `cot` as operand `k`, then `F` is
differentiable at `θ₀` and, for every coordinate `c` that moves exactly entry `a` of input `j`,
entry `a` of the gradient kernel of input `j` is entry `c` of the adjoint of its derivative at
`cot`. -/
theorem gradient_eq_adjoint_withCoords (e : Expr ℝ [.index] .scalar) {k : Nat} {n : UInt64}
    {read : Reader ℝ} (hk : ∀ o i y, read o i = .ok y → o < k) (x : Nat → UInt64 → ℝ)
    {ι : Type} [Fintype ι] [DecidableEq ι] (coord : Nat → UInt64 → Option ι)
    {θ₀ : EuclideanSpace ℝ ι} {F : EuclideanSpace ℝ ι → EuclideanSpace ℝ (Fin n.toNat)}
    (hF : ∀ᶠ θ in 𝓝 θ₀, ∀ r : Fin n.toNat, Expr.evalAt Arithmetic.ofOps e
      (read.withValues (withCoords x coord θ)) r.val.toUInt64 = .ok (F θ r))
    (hreg : ∀ r : Fin n.toNat,
      e.Regular (read.withValues (withCoords x coord θ₀)) (Env.output r.val.toUInt64))
    {R : Reader ℝ}
    (hR : ∀ o i y, read.withValues (withCoords x coord θ₀) o i = .ok y → R o i = .ok y)
    {cot : EuclideanSpace ℝ (Fin n.toNat)}
    (hcot : ∀ r : Fin n.toNat, R k r.val.toUInt64 = .ok (cot r)) :
    DifferentiableAt ℝ F θ₀ ∧ ∀ (j : Nat) (a : UInt64) (c : ι),
      (∀ o i, coord o i = some c ↔ o = j ∧ i = a) →
      Expr.evalAt Arithmetic.ofOps (e.gradient k j n) R a =
        .ok ((fderiv ℝ F θ₀).adjoint cot c) := by
  have hx : ∀ o i (y : ℝ), read o i = .ok y →
      HasFDerivAt (fun θ => withCoords x coord θ o i) (coordDeriv coord o i) θ₀ :=
    fun o i _ _ => hasFDerivAt_withCoords x coord θ₀ o i
  choose D hD hT using fun r : Fin n.toNat =>
    hasFDerivAt_evalAt_tangent (x := withCoords x coord) e hk hx (hF.mono fun θ h => h r)
      (hreg r)
  have hpi : HasFDerivAt (fun θ r => F θ r) (ContinuousLinearMap.pi D) θ₀ := hasFDerivAt_pi.mpr hD
  have htoLp := PiLp.hasFDerivAt_toLp (𝕜 := ℝ) 2 fun r => F θ₀ r
  have hFD : HasFDerivAt F ((PiLp.continuousLinearEquiv 2 ℝ fun _ : Fin n.toNat => ℝ).symm
      |>.toContinuousLinearMap.comp (ContinuousLinearMap.pi D)) θ₀ := (htoLp.comp θ₀ hpi :)
  refine ⟨hFD.differentiableAt, fun j a c hc => ?_⟩
  have hseed : ∀ r : Fin n.toNat, Expr.evalAt Arithmetic.ofOps (e.tangent k)
      (R.seed k j a) r.val.toUInt64 = .ok (D r (EuclideanSpace.single c 1)) := by
    intro r
    refine eval_eq_ok_of_reader _ (fun o i y h => ?_) _ (hT r (EuclideanSpace.single c 1))
    by_cases ho : o < k
    · simp only [Reader.dual, ho, ↓reduceIte] at h
      simp only [Reader.seed, ho, ↓reduceIte]
      exact hR o i y h
    · simp only [Reader.dual, ho, ↓reduceIte] at h
      simp only [Reader.seed, ho, ↓reduceIte]
      obtain ⟨z, -, hy⟩ := Reader.exists_ok_of_withValues h
      subst hy
      have hj : o - k = j ↔ o = k + j := by omega
      simp only [coordDeriv_single, hc, hj]
  rw [hFD.fderiv, evalAt_gradient, iterate_eq_sum (g := fun r => if h : r < n.toNat then
    cot ⟨r, h⟩ * D ⟨r, h⟩ (EuclideanSpace.single c 1) else 0) n.toNat fun r hr acc => ?_]
  · congr 1
    have hentry (v : EuclideanSpace ℝ ι) : v c = inner ℝ (EuclideanSpace.single c 1) v := by
      rw [EuclideanSpace.inner_single_left, map_one, one_mul]
    rw [Finset.sum_range, hentry, ContinuousLinearMap.adjoint_inner_right, PiLp.inner_apply]
    refine Finset.sum_congr rfl fun r _ => ?_
    simp [r.isLt]
  · have hcot' : R k r.toUInt64 = .ok (cot ⟨r, hr⟩) := hcot ⟨r, hr⟩
    have ht : Expr.evalAt Arithmetic.ofOps (e.tangent k) (R.seed k j a) r.toUInt64 =
        .ok (D ⟨r, hr⟩ (EuclideanSpace.single c 1)) := hseed ⟨r, hr⟩
    simp only [hcot', ht, ← except_pure, pure_bind, hr, ↓reduceDIte,
      Arithmetic.ofOps_binary_add, Arithmetic.ofOps_binary_mul]

/-- Over the reals, let the entries that `coord` selects move with `θ`, the other entries `x`
fixed. If `read` succeeds only below operand `k`, every output evaluation at `θ₀` succeeds and is
regular and `R` agrees with the inputs at `θ₀` and reads the cotangent `cot` as operand `k`, then
near `θ₀` the outputs are the entries of a map `F` that is differentiable at `θ₀`, and for every
coordinate `c` that moves exactly entry `a` of input `j`, entry `a` of the gradient kernel of input
`j` is entry `c` of the adjoint of its derivative at `cot`. -/
theorem exists_gradient_eq_adjoint_withCoords (e : Expr ℝ [.index] .scalar) {k : Nat}
    {n : UInt64} {read : Reader ℝ} (hk : ∀ o i y, read o i = .ok y → o < k)
    (x : Nat → UInt64 → ℝ) {ι : Type} [Fintype ι] [DecidableEq ι]
    (coord : Nat → UInt64 → Option ι) {θ₀ : EuclideanSpace ℝ ι}
    (hy : ∀ r : Fin n.toNat, ∃ y, Expr.evalAt Arithmetic.ofOps e
      (read.withValues (withCoords x coord θ₀)) r.val.toUInt64 = .ok y)
    (hreg : ∀ r : Fin n.toNat,
      e.Regular (read.withValues (withCoords x coord θ₀)) (Env.output r.val.toUInt64))
    {R : Reader ℝ}
    (hR : ∀ o i y, read.withValues (withCoords x coord θ₀) o i = .ok y → R o i = .ok y)
    {cot : EuclideanSpace ℝ (Fin n.toNat)}
    (hcot : ∀ r : Fin n.toNat, R k r.val.toUInt64 = .ok (cot r)) :
    ∃ F : EuclideanSpace ℝ ι → EuclideanSpace ℝ (Fin n.toNat),
      (∀ᶠ θ in 𝓝 θ₀, ∀ r : Fin n.toNat, Expr.evalAt Arithmetic.ofOps e
        (read.withValues (withCoords x coord θ)) r.val.toUInt64 = .ok (F θ r)) ∧
      DifferentiableAt ℝ F θ₀ ∧ ∀ (j : Nat) (a : UInt64) (c : ι),
        (∀ o i, coord o i = some c ↔ o = j ∧ i = a) →
        Expr.evalAt Arithmetic.ofOps (e.gradient k j n) R a =
          .ok ((fderiv ℝ F θ₀).adjoint cot c) := by
  have hf : ∀ r : Fin n.toNat, ∃ f : EuclideanSpace ℝ ι → ℝ, ∀ᶠ θ in 𝓝 θ₀,
      Expr.evalAt Arithmetic.ofOps e (read.withValues (withCoords x coord θ)) r.val.toUInt64 =
        .ok (f θ) := fun r => by
    obtain ⟨y, hy⟩ := hy r
    obtain ⟨f, _, hf, _⟩ := exists_hasFDerivAt_tangent (x := withCoords x coord) e hk
      (fun o i _ _ => hasFDerivAt_withCoords x coord θ₀ o i) hy (hreg r)
    exact ⟨f, hf⟩
  choose f hf using hf
  have hF : ∀ᶠ θ in 𝓝 θ₀, ∀ r : Fin n.toNat, Expr.evalAt Arithmetic.ofOps e
      (read.withValues (withCoords x coord θ)) r.val.toUInt64 =
        .ok ((WithLp.toLp 2 fun r => f r θ : EuclideanSpace ℝ (Fin n.toNat)) r) :=
    eventually_all.mpr hf
  exact ⟨fun θ => WithLp.toLp 2 fun r => f r θ, hF, gradient_eq_adjoint_withCoords e hk x coord
    (F := fun θ => WithLp.toLp 2 fun r => f r θ) hF hreg hR hcot⟩

/-- Over the reals, let the first `m` entries of input `j` of `e` move with `θ`, the other inputs
`x` fixed, and let `F θ` be the vector of the `n` outputs near `θ₀`. If `read` succeeds only below
operand `k`, every output evaluation at `θ₀` is regular and the reader `R` of the gradient kernel
agrees with the inputs at `θ₀` and reads the cotangent `cot` as operand `k`, then `F` is
differentiable at `θ₀` and the gradient kernel computes the adjoint of its derivative at `cot`. It
is `gradient_eq_adjoint_withCoords` at the selection `inputCoord j m`. -/
theorem gradient_eq_adjoint (e : Expr ℝ [.index] .scalar) {k j : Nat} {m n : UInt64}
    {read : Reader ℝ} (hk : ∀ o i y, read o i = .ok y → o < k) (x : Nat → UInt64 → ℝ)
    {θ₀ : EuclideanSpace ℝ (Fin m.toNat)}
    {F : EuclideanSpace ℝ (Fin m.toNat) → EuclideanSpace ℝ (Fin n.toNat)}
    (hF : ∀ᶠ θ in 𝓝 θ₀, ∀ r : Fin n.toNat, Expr.evalAt Arithmetic.ofOps e
      (read.withValues (withInput x j θ)) r.val.toUInt64 = .ok (F θ r))
    (hreg : ∀ r : Fin n.toNat,
      e.Regular (read.withValues (withInput x j θ₀)) (Env.output r.val.toUInt64))
    {R : Reader ℝ} (hR : ∀ o i y, read.withValues (withInput x j θ₀) o i = .ok y → R o i = .ok y)
    {cot : EuclideanSpace ℝ (Fin n.toNat)}
    (hcot : ∀ r : Fin n.toNat, R k r.val.toUInt64 = .ok (cot r)) :
    DifferentiableAt ℝ F θ₀ ∧ ∀ a : Fin m.toNat,
      Expr.evalAt Arithmetic.ofOps (e.gradient k j n) R a.val.toUInt64 =
        .ok ((fderiv ℝ F θ₀).adjoint cot a) :=
  have h := gradient_eq_adjoint_withCoords e hk x (inputCoord j m) hF hreg hR hcot
  ⟨h.1, fun a => h.2 j a.val.toUInt64 a (inputCoord_eq_some a)⟩

/-- Over the reals, let the first `m` entries of input `j` of `e` move with `θ`, the other inputs
`x` fixed. If `read` succeeds only below operand `k`, every output evaluation at `θ₀` succeeds and
is regular and `R` agrees with the inputs at `θ₀` and reads the cotangent `cot` as operand `k`,
then near `θ₀` the outputs are the entries of a map `F` that is differentiable at `θ₀`, and the
gradient kernel computes the adjoint of its derivative at `cot`. It is
`exists_gradient_eq_adjoint_withCoords` at the selection `inputCoord j m`. -/
theorem exists_gradient_eq_adjoint (e : Expr ℝ [.index] .scalar) {k j : Nat} {m n : UInt64}
    {read : Reader ℝ} (hk : ∀ o i y, read o i = .ok y → o < k) (x : Nat → UInt64 → ℝ)
    {θ₀ : EuclideanSpace ℝ (Fin m.toNat)}
    (hy : ∀ r : Fin n.toNat, ∃ y, Expr.evalAt Arithmetic.ofOps e
      (read.withValues (withInput x j θ₀)) r.val.toUInt64 = .ok y)
    (hreg : ∀ r : Fin n.toNat,
      e.Regular (read.withValues (withInput x j θ₀)) (Env.output r.val.toUInt64))
    {R : Reader ℝ} (hR : ∀ o i y, read.withValues (withInput x j θ₀) o i = .ok y → R o i = .ok y)
    {cot : EuclideanSpace ℝ (Fin n.toNat)}
    (hcot : ∀ r : Fin n.toNat, R k r.val.toUInt64 = .ok (cot r)) :
    ∃ F : EuclideanSpace ℝ (Fin m.toNat) → EuclideanSpace ℝ (Fin n.toNat),
      (∀ᶠ θ in 𝓝 θ₀, ∀ r : Fin n.toNat, Expr.evalAt Arithmetic.ofOps e
        (read.withValues (withInput x j θ)) r.val.toUInt64 = .ok (F θ r)) ∧
      DifferentiableAt ℝ F θ₀ ∧ ∀ a : Fin m.toNat,
        Expr.evalAt Arithmetic.ofOps (e.gradient k j n) R a.val.toUInt64 =
          .ok ((fderiv ℝ F θ₀).adjoint cot a) :=
  have ⟨F, hF, hd, hg⟩ :=
    exists_gradient_eq_adjoint_withCoords e hk x (inputCoord j m) hy hreg hR hcot
  ⟨F, hF, hd, fun a => hg j a.val.toUInt64 a (inputCoord_eq_some a)⟩

/-- Over the reals, let the first `m o` entries of every input `o < k` of `e` move with block `o`
of `θ`, the other entries `x` fixed, and let `F θ` be the vector of the `n` outputs near `θ₀`. If
`read` succeeds only below operand `k`, every output evaluation at `θ₀` is regular and the reader
`R` of the gradient kernels agrees with the inputs at `θ₀` and reads the cotangent `cot` as
operand `k`, then `F` is differentiable at `θ₀` and, for every input `j < k`, the gradient kernel
of input `j` computes block `j` of the adjoint of its derivative at `cot`. It is
`gradient_eq_adjoint_withCoords` at the selection `inputsCoord m`. -/
theorem gradient_eq_adjoint_withInputs (e : Expr ℝ [.index] .scalar) {k : Nat}
    {m : Fin k → UInt64} {n : UInt64} {read : Reader ℝ}
    (hk : ∀ o i y, read o i = .ok y → o < k) (x : Nat → UInt64 → ℝ)
    {θ₀ : EuclideanSpace ℝ (Σ o : Fin k, Fin (m o).toNat)}
    {F : EuclideanSpace ℝ (Σ o : Fin k, Fin (m o).toNat) → EuclideanSpace ℝ (Fin n.toNat)}
    (hF : ∀ᶠ θ in 𝓝 θ₀, ∀ r : Fin n.toNat, Expr.evalAt Arithmetic.ofOps e
      (read.withValues (withInputs x θ)) r.val.toUInt64 = .ok (F θ r))
    (hreg : ∀ r : Fin n.toNat,
      e.Regular (read.withValues (withInputs x θ₀)) (Env.output r.val.toUInt64))
    {R : Reader ℝ}
    (hR : ∀ o i y, read.withValues (withInputs x θ₀) o i = .ok y → R o i = .ok y)
    {cot : EuclideanSpace ℝ (Fin n.toNat)}
    (hcot : ∀ r : Fin n.toNat, R k r.val.toUInt64 = .ok (cot r)) :
    DifferentiableAt ℝ F θ₀ ∧ ∀ (j : Fin k) (a : Fin (m j).toNat),
      Expr.evalAt Arithmetic.ofOps (e.gradient k j n) R a.val.toUInt64 =
        .ok ((fderiv ℝ F θ₀).adjoint cot ⟨j, a⟩) :=
  have h := gradient_eq_adjoint_withCoords e hk x (inputsCoord m) hF hreg hR hcot
  ⟨h.1, fun j a => h.2 j a.val.toUInt64 ⟨j, a⟩ (inputsCoord_eq_some j a)⟩

/-- Over the reals, let the first `m o` entries of every input `o < k` of `e` move with block `o`
of `θ`, the other entries `x` fixed. If `read` succeeds only below operand `k`, every output
evaluation at `θ₀` succeeds and is regular and `R` agrees with the inputs at `θ₀` and reads the
cotangent `cot` as operand `k`, then near `θ₀` the outputs are the entries of a map `F` that is
differentiable at `θ₀`, and the gradient kernel of each input `j < k` computes block `j` of the
adjoint of its derivative at `cot`. It is `exists_gradient_eq_adjoint_withCoords` at the selection
`inputsCoord m`. -/
theorem exists_gradient_eq_adjoint_withInputs (e : Expr ℝ [.index] .scalar) {k : Nat}
    {m : Fin k → UInt64} {n : UInt64} {read : Reader ℝ}
    (hk : ∀ o i y, read o i = .ok y → o < k) (x : Nat → UInt64 → ℝ)
    {θ₀ : EuclideanSpace ℝ (Σ o : Fin k, Fin (m o).toNat)}
    (hy : ∀ r : Fin n.toNat, ∃ y, Expr.evalAt Arithmetic.ofOps e
      (read.withValues (withInputs x θ₀)) r.val.toUInt64 = .ok y)
    (hreg : ∀ r : Fin n.toNat,
      e.Regular (read.withValues (withInputs x θ₀)) (Env.output r.val.toUInt64))
    {R : Reader ℝ}
    (hR : ∀ o i y, read.withValues (withInputs x θ₀) o i = .ok y → R o i = .ok y)
    {cot : EuclideanSpace ℝ (Fin n.toNat)}
    (hcot : ∀ r : Fin n.toNat, R k r.val.toUInt64 = .ok (cot r)) :
    ∃ F : EuclideanSpace ℝ (Σ o : Fin k, Fin (m o).toNat) → EuclideanSpace ℝ (Fin n.toNat),
      (∀ᶠ θ in 𝓝 θ₀, ∀ r : Fin n.toNat, Expr.evalAt Arithmetic.ofOps e
        (read.withValues (withInputs x θ)) r.val.toUInt64 = .ok (F θ r)) ∧
      DifferentiableAt ℝ F θ₀ ∧ ∀ (j : Fin k) (a : Fin (m j).toNat),
        Expr.evalAt Arithmetic.ofOps (e.gradient k j n) R a.val.toUInt64 =
          .ok ((fderiv ℝ F θ₀).adjoint cot ⟨j, a⟩) :=
  have ⟨F, hF, hd, hg⟩ :=
    exists_gradient_eq_adjoint_withCoords e hk x (inputsCoord m) hy hreg hR hcot
  ⟨F, hF, hd, fun j a => hg j a.val.toUInt64 ⟨j, a⟩ (inputsCoord_eq_some j a)⟩

/-- Over the reals, a fold from `0` whose step adds to the accumulator the value `g r` of `body`
at step `r`, whatever the accumulator, evaluates to the sum of `g` over the `c` steps of its
count. -/
theorem eval_fold_eq_sum {Γ : List Ty} (read : Reader ℝ) (env : Env ℝ Γ)
    {count : Expr ℝ Γ .index} {c : UInt64} (hc : count.eval Arithmetic.ofOps read env = .ok c)
    {body : Expr ℝ (.scalar :: .index :: Γ) .scalar} {g : Nat → ℝ}
    (hb : ∀ r < c.toNat, ∀ acc : ℝ, body.eval Arithmetic.ofOps read
      (Env.push (t := .scalar) acc (Env.push (t := .index) r.toUInt64 env)) = .ok (g r)) :
    (Expr.fold count (.scalar 0) (.binary .add (.var .zero) body)).eval Arithmetic.ofOps read
      env = .ok (∑ r ∈ Finset.range c.toNat, g r) := by
  have hstep : ∀ r < c.toNat, ∀ acc : ℝ, (Expr.binary .add (.var .zero) body).eval
      Arithmetic.ofOps read (Env.push (t := .scalar) acc (Env.push (t := .index) r.toUInt64 env)) =
        .ok (acc + g r) := by
    intro r hr acc
    simp only [eval, Env.get_push_zero, hb r hr acc, ← except_pure, pure_bind,
      Arithmetic.ofOps_binary_add]
  have h := iterate_eq_sum (step := fun i acc => (Expr.binary .add (.var .zero) body).eval
    Arithmetic.ofOps read (Env.push (t := .scalar) acc (Env.push (t := .index) i env)))
    c.toNat hstep
  exact except_bind_eq_ok.mpr ⟨c, hc, except_bind_eq_ok.mpr ⟨0, rfl, h⟩⟩

/-- Over the reals, the evaluation at output `i` of a fold from `0` whose step adds to the
accumulator the value `g r` of `body` at step `r`, whatever the accumulator, is the sum of `g`
over the `c` steps of its count. -/
theorem evalAt_fold_eq_sum (read : Reader ℝ) (i : UInt64) {count : Expr ℝ [.index] .index}
    {c : UInt64} (hc : count.eval Arithmetic.ofOps read (Env.output i) = .ok c)
    {body : Expr ℝ [.scalar, .index, .index] .scalar} {g : Nat → ℝ}
    (hb : ∀ r < c.toNat, ∀ acc : ℝ, body.eval Arithmetic.ofOps read
      (Env.push (t := .scalar) acc (Env.push (t := .index) r.toUInt64 (Env.output i))) =
        .ok (g r)) :
    Expr.evalAt Arithmetic.ofOps (.fold count (.scalar 0) (.binary .add (.var .zero) body)) read i =
      .ok (∑ r ∈ Finset.range c.toNat, g r) :=
  eval_fold_eq_sum read (Env.output i) hc hb

end Expr

end TorchLean.Kernel
