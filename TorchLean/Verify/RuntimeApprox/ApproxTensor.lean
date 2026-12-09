/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Graph.Forward

/-!
# NF Tensor Approximation Plumbing

Shape-generic lemmas about `ApproxTensor`. An `ApproxTensor` budget bounds the `L∞` norm
`Tensor.maxAbs` of the error, so it caps the error of every entry. The NF operator proofs use
these lemmas to turn scalar absolute-error bounds into forward-error bounds on whole tensors.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open TorchLean.Tensor
open Robustness

noncomputable section

/-! ## Tensor Approximation Plumbing -/

/--
On scalar tensors, `ApproxTensor (Tensor.scalar x) (Tensor.scalar xR) eps` is equivalent to the
absolute-error inequality `|toSpec xR - x| ≤ eps`.
-/
theorem approxTensor_scalar_iff {α : Type} [Storage α] {toSpec : α → ℝ}
    {x : ℝ} {xR : α} {eps : ℝ} :
    ApproxTensor (α := α) (toSpec := toSpec) (Tensor.scalar x) (Tensor.scalar xR) eps ↔
      abs (toSpec xR - x) ≤ eps := by
  -- On scalar tensors `distance Tensor.maxAbs` is `|x - toSpec xR|`, and `abs_sub_comm` turns it
  -- into the stated `|toSpec xR - x|`.
  constructor
  · intro h
    have h' : abs (x - toSpec xR) ≤ eps := by
      simpa [ApproxTensor,
        distance, Tensor.maxAbs_dim, Tensor.maxAbs_scalar_of_nonneg, Tensor.sub_def,
        Tensor.zipWith_scalar, Tensor.item, Algebraic.abs, MathFunctions.abs] using h
    simpa [abs_sub_comm] using h'
  · intro h
    have h' : abs (x - toSpec xR) ≤ eps := by
      simpa [abs_sub_comm] using h
    simpa [ApproxTensor,
      distance, Tensor.maxAbs_dim, Tensor.maxAbs_scalar_of_nonneg, Tensor.sub_def,
      Tensor.zipWith_scalar, Tensor.item, Algebraic.abs, MathFunctions.abs] using h'

/-- For rank-zero tensors, `ApproxTensor x xR eps` is equivalent to
`|toSpec xR.item - x.item| ≤ eps`. -/
theorem approxTensor_scalar_item_iff {α : Type} [Storage α] {toSpec : α → ℝ}
    {x : Tensor ℝ .scalar} {xR : Tensor α .scalar} {eps : ℝ} :
    ApproxTensor (α := α) (toSpec := toSpec) x xR eps ↔
      abs (toSpec xR.item - x.item) ≤ eps := by
  rw [← Tensor.scalar_item x, ← Tensor.scalar_item xR]
  simpa only [Tensor.item_scalar] using
    (approxTensor_scalar_iff (α := α) (toSpec := toSpec)
      (x := x.item) (xR := xR.item) (eps := eps))

/--
If `xS` approximates `xR` within `eps`, then each slice `xS.unstack i` approximates `xR.unstack i`
within the same `eps`.
-/
theorem ApproxTensor.unstack {α : Type} [Storage α] {toSpec : α → ℝ} {n : Nat} {s : Shape}
    {xS : Tensor ℝ (.dim n s)} {xR : Tensor α (.dim n s)} {eps : ℝ}
    (h : ApproxTensor (α := α) (toSpec := toSpec) xS xR eps) (i : Fin n) :
    ApproxTensor (α := α) (toSpec := toSpec)
      (xS.unstack i)
      (xR.unstack i)
      eps := by
  have hComp :=
    Tensor.maxAbs_unstack_le
      (t := xS -
        Tensor.map toSpec xR) i
  have hResult := le_trans hComp h
  simpa [ApproxTensor, distance,
    Tensor.sub_def,
    ← Tensor.unstack_map,
    ← Tensor.unstack_zipWith] using hResult

/-- A tensor approximation within `eps` bounds the error of every entry, at any shape:
`|toSpec (xR index) - xS index| ≤ eps` for each coordinate `index`. -/
protected theorem ApproxTensor.abs_sub_le {α : Type} [Storage α] {toSpec : α → ℝ} {s : Shape}
    {xS : Tensor ℝ s} {xR : Tensor α s} {eps : ℝ}
    (h : ApproxTensor (toSpec := toSpec) xS xR eps) (index : s.Coord) :
    |toSpec (xR index) - xS index| ≤ eps := by
  induction s with
  | scalar =>
      cases index
      exact (approxTensor_scalar_item_iff (toSpec := toSpec)).mp h
  | dim n s ih =>
      simpa only [Tensor.unstack_apply] using
        ih (unstack h index.1) index.2

/-- The budget `eps` of any tensor approximation is nonnegative, because it bounds a norm.

The argument uses nothing about the runtime scalar type, so it lives here once for every backend.
-/
theorem ApproxTensor.eps_nonneg {α : Type} [Storage α] {toSpec : α → ℝ} {s : Shape}
    {xS : Tensor ℝ s} {xR : Tensor α s} {eps : ℝ}
    (hx : ApproxTensor (α := α) (toSpec := toSpec) xS xR eps) : 0 ≤ eps := by
  have h0 :
      0 ≤ distance (α := ℝ) Tensor.maxAbs xS
        (Tensor.map toSpec xR) := by
    simpa [distance] using
      (Tensor.maxAbs_nonneg
        (t := xS -
          Tensor.map toSpec xR))
  exact le_trans h0 hx

/-- If each slice `xS.unstack i` approximates `xR.unstack i` within one common budget `eps`, then
`xS` approximates `xR` within `eps`. The side condition `0 ≤ eps` covers the case `n = 0`.

The lemma is the converse of `ApproxTensor.unstack`. It is polymorphic in the runtime element
type, so every backend with a `Storage` instance can use the same structural proof.
-/
theorem approxTensor_dim_of_forall {α : Type} [Storage α] {toSpec : α → ℝ}
    {n : Nat} {s : Shape}
    {xS : Tensor ℝ (.dim n s)} {xR : Tensor α (.dim n s)} {eps : ℝ}
    (hε : 0 ≤ eps)
    (h : ∀ i : Fin n,
      ApproxTensor (α := α) (toSpec := toSpec)
        (xS.unstack i) (xR.unstack i) eps) :
    ApproxTensor (α := α) (toSpec := toSpec) xS xR eps := by
  classical
  let xSf := Tensor.unstack xS
  let xRf := Tensor.unstack xR
  rw [show xS = Tensor.stackLeading xSf from (Tensor.stackLeading_unstack xS).symm]
  rw [show xR = Tensor.stackLeading xRf from (Tensor.stackLeading_unstack xR).symm]
  change ∀ i, ApproxTensor (α := α) (toSpec := toSpec) (xSf i) (xRf i) eps at h
  have hf :
      ∀ i ∈ List.finRange n,
        distance (α := ℝ) Tensor.maxAbs (xSf i)
            (Tensor.map toSpec (xRf i)) ≤ eps := by
    intro i _hi
    simpa [ApproxTensor] using h i
  have hfold :=
    TorchLean.List.foldl_max_le_of_le (List.finRange n)
      (fun i =>
        distance (α := ℝ) Tensor.maxAbs (xSf i)
          (Tensor.map toSpec (xRf i)))
      (acc := (0 : ℝ)) (eps := eps) hε hf
  simpa [ApproxTensor, distance,
    Tensor.maxAbs_dim, Tensor.maxAbs_scalar_of_nonneg, Algebraic.abs, MathFunctions.abs,
    Tensor.sub_def,
    Tensor.map_stackLeading,
    Tensor.zipWith_stackLeading,
    Tensor.unstack_stackLeading,
    ← Tensor.unstack_map,
    Tensor.zipWith_unstack] using hfold

-- ---------------------------------------------------------------------------
-- Generic lifting lemmas for elementwise ops (`Tensor.map`, `zipWith`)
-- ---------------------------------------------------------------------------

/-- A uniform entrywise bound is a tensor approximation, the converse of `ApproxTensor.abs_sub_le`.
-/
theorem approxTensor_of_forall {α : Type} [Storage α] {toSpec : α → ℝ} {s : Shape}
    {xS : Tensor ℝ s} {xR : Tensor α s} {eps : ℝ} (hε : 0 ≤ eps)
    (h : ∀ index : s.Coord, |toSpec (xR index) - xS index| ≤ eps) :
    ApproxTensor (toSpec := toSpec) xS xR eps := by
  induction s with
  | scalar =>
      exact (approxTensor_scalar_item_iff (toSpec := toSpec)).mpr (h PUnit.unit)
  | dim n s ih =>
      refine approxTensor_dim_of_forall hε fun i => ih fun index => ?_
      simpa only [Tensor.unstack_apply] using h (i, index)

/-- Approximation is stable under transporting both tensors along the same shape equality. -/
theorem ApproxTensor.castShape {α : Type} [Storage α] {toSpec : α → ℝ} {s t : Shape} (h : s = t)
    {xS : Tensor ℝ s} {xR : Tensor α s} {eps : ℝ}
    (hx : ApproxTensor (toSpec := toSpec) xS xR eps) :
    ApproxTensor (toSpec := toSpec) (Tensor.castShape xS h) (Tensor.castShape xR h) eps := by
  cases h
  simpa using hx

/-- If `toSpec cR` is within `eps` of `cS`, then `Tensor.full s cR` approximates `Tensor.full s cS`
within `eps` at every shape `s`: filling copies the scalar, so no rounding occurs. -/
theorem ApproxTensor.full {α : Type} [Storage α] {toSpec : α → ℝ} {cS : ℝ} {cR : α} {eps : ℝ}
    (h : |toSpec cR - cS| ≤ eps) {s : Shape} :
    ApproxTensor (toSpec := toSpec) (Tensor.full s cS) (Tensor.full s cR) eps :=
  approxTensor_of_forall (le_trans (abs_nonneg _) h) fun _ => by simpa using h

/-- Filling with the item of an approximate scalar tensor keeps its budget (`ApproxTensor.full`). -/
theorem ApproxTensor.full_item {α : Type} [Storage α] {toSpec : α → ℝ} {s : Shape}
    {xS : Tensor ℝ .scalar} {xR : Tensor α .scalar} {eps : ℝ}
    (hx : ApproxTensor (toSpec := toSpec) xS xR eps) :
    ApproxTensor (toSpec := toSpec) (Tensor.full s xS.item) (Tensor.full s xR.item) eps :=
  full ((approxTensor_scalar_item_iff (toSpec := toSpec)).mp hx)

/-- Broadcasting preserves the approximation tolerance: each output entry copies an input. -/
theorem ApproxTensor.broadcast {α : Type} [Storage α] {toSpec : α → ℝ} {s t : Shape}
    (dims : Fin s.rank → Fin t.rank) (hdims : Shape.BroadcastDims s t dims)
    {xS : Tensor ℝ s} {xR : Tensor α s} {eps : ℝ}
    (hx : ApproxTensor (toSpec := toSpec) xS xR eps) :
    ApproxTensor (toSpec := toSpec)
      (Tensor.broadcast xS t dims hdims) (Tensor.broadcast xR t dims hdims) eps :=
  approxTensor_of_forall (eps_nonneg hx) fun index => by
    simpa only [Tensor.broadcast_apply] using hx.abs_sub_le _

/-- Concatenating any number `k` of tensors along `dim` preserves a common approximation tolerance:
each output entry copies an entry of one input. The side condition `0 ≤ eps` covers `k = 0`. With
`ApproxTensor.narrow` for the blocks of its pullback, this covers `Op.cat` at every number of
inputs, which `#roundoff_coverage` samples at two. -/
theorem ApproxTensor.cat {α : Type} [Storage α] {toSpec : α → ℝ} {s : Shape} {k : Nat}
    (dim : Fin s.rank) (sizes : Fin k → Nat) {xsS : (i : Fin k) → Tensor ℝ (s.set dim (sizes i))}
    {xsR : (i : Fin k) → Tensor α (s.set dim (sizes i))} {eps : ℝ} (hε : 0 ≤ eps)
    (hxs : ∀ i, ApproxTensor (toSpec := toSpec) (xsS i) (xsR i) eps) (out : Shape)
    (hout : out = s.set dim (∑ i, sizes i)) :
    ApproxTensor (toSpec := toSpec)
      (Tensor.cat dim sizes xsS out hout) (Tensor.cat dim sizes xsR out hout) eps :=
  approxTensor_of_forall hε fun index => by
    rw [Tensor.cat_apply, Tensor.cat_apply]
    exact (hxs _).abs_sub_le _

/-- Narrowing along `dim` preserves the approximation tolerance: each output entry copies an input
entry. -/
theorem ApproxTensor.narrow {α : Type} [Storage α] {toSpec : α → ℝ} {s : Shape}
    {xS : Tensor ℝ s} {xR : Tensor α s} {eps : ℝ}
    (hx : ApproxTensor (toSpec := toSpec) xS xR eps) (dim : Fin s.rank) (start length : Nat)
    (h : start + length ≤ s.extent dim) :
    ApproxTensor (toSpec := toSpec)
      (Tensor.narrow xS dim start length h) (Tensor.narrow xR dim start length h) eps :=
  approxTensor_of_forall (eps_nonneg hx) fun index => by
    rw [Tensor.narrow_apply, Tensor.narrow_apply]
    exact hx.abs_sub_le _

/--
Lift a scalar approximation bound to an elementwise `Tensor.map`.

Given `ApproxTensor xS xR eps`, an entrywise domain `Tensor.Forall predicate xS`, and a scalar bound
`|toSpec (fR xR) - fS x| ≤ bnd xR eps` for every exact `x` in the domain and runtime `xR` within
`eps` of it, the tensors `Tensor.map fS xS` and `Tensor.map fR xR` agree within the
`Tensor.maxAbs` of the pointwise bounds. The bound reads the runtime entry, so a budget computed
from runtime intermediates, such as the rounded denominator of the sigmoid, is one, and a budget of
the decoded value is `fun a => bnd (toSpec a)`. An unrestricted operation takes
`Tensor.forall_true xS`; a restricted one, such as square root on a positive domain, states its
domain once at the scalar level.
-/
theorem ApproxTensor.map {α : Type} [Storage α] {toSpec : α → ℝ} {s : Shape}
    {predicate : ℝ → Prop} (fS : ℝ → ℝ) (fR : α → α) (bnd : α → ℝ → ℝ) :
    ∀ {xS : Tensor ℝ s} {xR : Tensor α s} {eps : ℝ},
      ApproxTensor (α := α) (toSpec := toSpec) xS xR eps →
      Tensor.Forall predicate xS →
        (∀ {x : ℝ} {xR : α},
          predicate x →
          abs (toSpec xR - x) ≤ eps →
            abs (toSpec (fR xR) - fS x) ≤ bnd xR eps) →
        ApproxTensor (α := α) (toSpec := toSpec)
          (Tensor.map (shape := s) fS xS)
          (Tensor.map (shape := s) fR xR)
          (Tensor.maxAbs (Tensor.map (fun a => bnd a eps) xR)) := by
  intro xS xR eps hx hdom hscalar
  induction s with
  | scalar =>
      rw [← Tensor.scalar_item xS, ← Tensor.scalar_item xR] at hx ⊢
      rw [Tensor.map_scalar, Tensor.map_scalar]
      have hx' :=
        (approxTensor_scalar_iff (α := α) (toSpec := toSpec)
          (x := xS.item) (xR := xR.item) (eps := eps)).1 hx
      have hdom' : predicate xS.item := by
        simpa [Tensor.Forall] using hdom
      have herr := hscalar hdom' hx'
      exact
        (approxTensor_scalar_iff (α := α) (toSpec := toSpec)
          (x := fS xS.item) (xR := fR xR.item)
          (eps := Tensor.maxAbs
            (Tensor.map (fun a => bnd a eps)
              (Tensor.scalar xR.item)))).2 (by
                simpa [Tensor.maxAbs_dim, Tensor.maxAbs_scalar_of_nonneg,
                  Tensor.item, Algebraic.abs, MathFunctions.abs] using
                  (le_trans herr (le_abs_self (bnd xR.item eps))))
  | dim n inner ih =>
      let boundTensor :=
        Tensor.map (fun a => bnd a eps) xR
      let bound := Tensor.maxAbs boundTensor
      have hbound : 0 ≤ bound := Tensor.maxAbs_nonneg boundTensor
      apply approxTensor_dim_of_forall hbound
      intro i
      have hxI :=
        unstack (α := α) (toSpec := toSpec)
          (xS := xS) (xR := xR) (eps := eps) hx i
      have hdomI : Tensor.Forall predicate (xS.unstack i) := hdom i
      have hlocal := ih hxI hdomI
      have hle :
          Tensor.maxAbs
              (Tensor.map (fun a => bnd a eps) (xR.unstack i)) ≤
            bound := by
        have h := Tensor.maxAbs_unstack_le boundTensor i
        simpa [bound, boundTensor,
          ← Tensor.unstack_map] using h
      have hmono := mono hlocal hle
      simpa [bound, boundTensor,
        ← Tensor.unstack_map] using hmono

/--
Lift a scalar approximation bound to an elementwise `zipWith`.

It is the binary analogue of `map`, and the tensor bounds for elementwise addition, subtraction,
multiplication and safe division (`ApproxTensor.clampedDiv`) go through it.
-/
theorem ApproxTensor.zipWith {α : Type} [Storage α] {toSpec : α → ℝ}
    {s : Shape}
    (fS : ℝ → ℝ → ℝ) (fR : α → α → α)
    (bnd : ℝ → ℝ → ℝ → ℝ → ℝ) :
    ∀ {xS yS : Tensor ℝ s} {xR yR : Tensor α s} {epsx epsy : ℝ},
      ApproxTensor (α := α) (toSpec := toSpec) xS xR epsx →
      ApproxTensor (α := α) (toSpec := toSpec) yS yR epsy →
        (∀ {x y : ℝ} {xR yR : α},
          abs (toSpec xR - x) ≤ epsx →
          abs (toSpec yR - y) ≤ epsy →
            abs (toSpec (fR xR yR) - fS x y) ≤ bnd (toSpec xR) (toSpec yR) epsx epsy) →
        ApproxTensor (α := α) (toSpec := toSpec)
          (Tensor.zipWith fS xS yS)
          (Tensor.zipWith fR xR yR)
          (Tensor.maxAbs
            (Tensor.zipWith (fun a b => bnd a b epsx epsy)
              (Tensor.map toSpec xR)
              (Tensor.map toSpec yR))) := by
  intro xS yS xR yR epsx epsy hx hy hscalar
  induction s with
  | scalar =>
      rw [← Tensor.scalar_item xS, ← Tensor.scalar_item xR] at hx
      rw [← Tensor.scalar_item yS, ← Tensor.scalar_item yR] at hy
      rw [← Tensor.scalar_item xS, ← Tensor.scalar_item yS,
        ← Tensor.scalar_item xR, ← Tensor.scalar_item yR]
      rw [Tensor.zipWith_scalar, Tensor.zipWith_scalar]
      have hx' :=
        (approxTensor_scalar_iff (α := α) (toSpec := toSpec)
          (x := xS.item) (xR := xR.item) (eps := epsx)).1 hx
      have hy' :=
        (approxTensor_scalar_iff (α := α) (toSpec := toSpec)
          (x := yS.item) (xR := yR.item) (eps := epsy)).1 hy
      have herr :
          abs (toSpec (fR xR.item yR.item) - fS xS.item yS.item) ≤
            bnd (toSpec xR.item) (toSpec yR.item) epsx epsy :=
        hscalar hx' hy'
      have herr' :
          abs (toSpec (fR xR.item yR.item) - fS xS.item yS.item) ≤
            abs (bnd (toSpec xR.item) (toSpec yR.item) epsx epsy) :=
        le_trans herr (le_abs_self _)
      exact
        (approxTensor_scalar_iff (α := α) (toSpec := toSpec)
          (x := fS xS.item yS.item) (xR := fR xR.item yR.item)
          (eps := Tensor.maxAbs
            (Tensor.zipWith (fun a b => bnd a b epsx epsy)
              (Tensor.map toSpec (Tensor.scalar xR.item))
              (Tensor.map toSpec (Tensor.scalar yR.item))))).2 (by
                simpa [Tensor.maxAbs_dim, Tensor.maxAbs_scalar_of_nonneg,
                  Tensor.item, Algebraic.abs, MathFunctions.abs] using herr')
  | dim n s ih =>
      let boundTensor :=
        Tensor.zipWith (fun a b => bnd a b epsx epsy)
          (Tensor.map toSpec xR)
          (Tensor.map toSpec yR)
      let B := Tensor.maxAbs boundTensor
      have hB_nonneg : 0 ≤ B := Tensor.maxAbs_nonneg boundTensor
      apply approxTensor_dim_of_forall hB_nonneg
      intro i
      have hx_i :=
        unstack (α := α) (toSpec := toSpec)
          (xS := xS) (xR := xR) (eps := epsx) hx i
      have hy_i :=
        unstack (α := α) (toSpec := toSpec)
          (xS := yS) (xR := yR) (eps := epsy) hy i
      have hih :=
        ih (xS := xS.unstack i) (yS := yS.unstack i)
          (xR := xR.unstack i) (yR := yR.unstack i) hx_i hy_i
      have hB_ge := Tensor.maxAbs_unstack_le boundTensor i
      have hB_ge' :
          Tensor.maxAbs
              (Tensor.zipWith (fun a b => bnd a b epsx epsy)
                (Tensor.map toSpec (xR.unstack i))
                (Tensor.map toSpec (yR.unstack i)))
            ≤ B := by
        simpa [B, boundTensor,
          ← Tensor.unstack_map,
          ← Tensor.unstack_zipWith] using hB_ge
      have hmono := mono hih hB_ge'
      simpa [B, boundTensor,
        ← Tensor.unstack_map,
        ← Tensor.unstack_zipWith] using hmono

section

variable {α : Type} [Storage α]

-- ---------------------------------------------------------------------------
-- Writes into contexts, as a reverse-mode node scatters its parent cotangents
-- ---------------------------------------------------------------------------

/-- The single-entry context `TensorPack.single idx v` is the zero context with the entry at
`idx.pos` replaced by `v`. -/
theorem TensorPack.single_eq_set [Zero α] {Γ : List Shape} {s : Shape} (idx : Idx Γ s)
    (v : Tensor α s) :
    TensorPack.single idx v =
      (TensorPack.fill (0 : α) (ss := Γ)).set idx.pos (Tensor.castShape v idx.get_eq.symm) := by
  obtain ⟨⟨i, hi⟩, h⟩ := idx
  induction Γ generalizing i with
  | nil => exact absurd hi (Nat.not_lt_zero i)
  | cons s0 Γ ih =>
      cases i with
      | zero => rfl
      | succ i =>
          simp only [TensorPack.single, TensorPack.fill, Pack.fill, Pack.set]
          exact congrArg _ (ih i (Nat.lt_of_succ_lt_succ hi) (by simpa using h))

/-- Replacing the entry at one position of two approximating contexts by approximating tensors
keeps them approximating, with the bound at that position replaced. -/
theorem RuntimeApprox.ApproxCtx.set {toSpec : α → ℝ} :
    {Γ : List Shape} → {xS : TensorPack ℝ Γ} → {xR : TensorPack α Γ} →
      {eps : RuntimeApprox.ErrorBounds Γ} → (i : Fin Γ.length) →
      {vS : Tensor ℝ (Γ.get i)} → {vR : Tensor α (Γ.get i)} → {e : ℝ} →
      RuntimeApprox.ApproxCtx (α := α) toSpec xS xR eps →
      ApproxTensor (α := α) (toSpec := toSpec) vS vR e →
        RuntimeApprox.ApproxCtx (α := α) toSpec (xS.set i vS) (xR.set i vR) (eps.set i e)
  | [], .nil, .nil, .nil, i, _, _, _, _, _ => nomatch i
  | _ :: _, .cons _ _, .cons _ _, .cons _ _, ⟨0, _⟩, _, _, _, hx, hv => ⟨hv, hx.2⟩
  | _ :: _, .cons _ _, .cons _ _, .cons _ _, ⟨Nat.succ i, hi⟩, _, _, _, hx, hv =>
      ⟨hx.1, RuntimeApprox.ApproxCtx.set ⟨i, Nat.lt_of_succ_lt_succ hi⟩ hx.2 hv⟩

/-- Where the runtime zero reads as `0`, the zero context approximates the zero context at bound
`0`. -/
theorem RuntimeApprox.ApproxCtx.zero [Zero α] {toSpec : α → ℝ} (h : toSpec 0 = 0) :
    ∀ {Γ : List Shape}, RuntimeApprox.ApproxCtx (α := α) toSpec
      (TensorPack.fill (0 : ℝ) (ss := Γ)) (TensorPack.fill (0 : α) (ss := Γ))
      (Pack.fill fun _ => (0 : ℝ))
  | [] => trivial
  | _ :: _ => ⟨ApproxTensor.full (by simp [h]), RuntimeApprox.ApproxCtx.zero h⟩

/-- Where the runtime zero reads as `0`, a tensor within its bound written into the zero context is
within the bound at its position and `0` elsewhere. A context with several contributions is a
`TensorPack.add` of such contexts, bounded by `RuntimeApprox.ApproxCtx.add_of`. -/
theorem RuntimeApprox.ApproxCtx.single [Zero α] {toSpec : α → ℝ} (h : toSpec 0 = 0)
    {s : Shape} {tS : Tensor ℝ s} {tA : Tensor α s} {e : ℝ}
    (ht : ApproxTensor (α := α) (toSpec := toSpec) tS tA e) {Γ : List Shape} (idx : Idx Γ s) :
    RuntimeApprox.ApproxCtx (α := α) toSpec (TensorPack.single (α := ℝ) idx tS)
      (TensorPack.single (α := α) idx tA) ((Pack.fill fun _ => (0 : ℝ)).set idx.pos e) := by
  rw [TensorPack.single_eq_set, TensorPack.single_eq_set]
  exact (RuntimeApprox.ApproxCtx.zero h).set idx.pos (ApproxTensor.castShape idx.get_eq.symm ht)

end

end

end TorchLean
