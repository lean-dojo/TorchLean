/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Floats.IEEE754.BlockedDot
public import TorchLean.Verify.Floats.IEEE754.ZeroStart
import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native

/-!
# Native binary32 sums and blocked dot products

Lean's `Float32` operations are IEEE binary32 operations, and FloatLib imports a native value into
the configured binary32 format with `ofFloat32`. The import of a native sum or fused multiply-add
of finite imports is the configured operation of the imports
(`ExecFloat.Binary.ofFloat32_add_of_isFinite`, `Roundoff.toModel_ofFloat32_fma`), and a finite
configured sum or fused multiply-add has finite operands. So when the configured loop over the
imports is finite, the import of the native blocked dot product is that loop
(`ofFloat32_kernelEntry`), and a native sum in an order has the real value of the configured sum
of the imports (`Roundoff.toReal_ofFloat32_fold_add`), which does not tell the signs of a zero
apart. The bounds of `abs_fold_add_sub_sum_le` and `abs_kernelEntry_sub_le` then hold of the native
loops:

* `abs_float32_fold_add_sub_sum_le`: a native sum in any order from a start whose import is zero;
* `ofFloat32_kernelEntry` and `abs_float32_kernelEntry_sub_le`: FloatLib's
  `BlockedDot.kernelEntry` run with `Float32.fma` and `Float32` addition.

The premise of each is that the configured loop over the imports is finite, as in
`Roundoff.toReal_ofFloat32_fold_add`. Lean's conversions between `Float32` and `Float` are opaque,
so a wide accumulation through them has no instance here; with conversions given by their models,
`abs_fold_wide_sub_le` bounds it.

## Verifying a kernel

Write the native kernel as a loop of `Float32` additions and fused multiply-adds whose order is
an order of `Tensor.ReduceOrder` or the blocked dot product. Prove that the kernel computes that
loop, and the theorem above bounds the import of its result, given that the configured loop over
the imports is finite.
-/

@[expose] public section

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open ExecFloat.Binary (toModel isFinite ofFloat32)
open FloatLib.Numerics.BlockedDot (blockCount blockDot blockPartial kernelEntry)

namespace TorchLean.IEEE754

open Tensor (ReduceOrder)

/-- A map that commutes with each step of a left fold where the image of the step satisfies `p`
carries the fold to the fold of the images, when `p` of a step's image gives `p` of the
accumulator and the start values correspond. -/
private theorem map_foldl {α β γ : Type*} {p : γ → Prop} (f : β → γ) {step : β → α → β}
    {step' : γ → α → γ} (hback : ∀ x i, p (step' x i) → p x)
    (hstep : ∀ x i, p (step' (f x) i) → f (step x i) = step' (f x) i) :
    ∀ (l : List α) {init : β} {init' : γ}, (p init' → f init = init') →
      p (l.foldl step' init') → f (l.foldl step init) = l.foldl step' init' := by
  intro l
  induction l with
  | nil => exact fun hinit h => hinit h
  | cons i l ih =>
    intro init init' hinit h
    simp only [List.foldl_cons] at h ⊢
    refine ih (fun hi => ?_) h
    have e := hinit (hback _ _ hi)
    subst e
    exact hstep init i hi

/-- The import of a native fused multiply-add of finite imports is the configured fused
multiply-add of the imports. -/
private theorem ofFloat32_fma_eq {x y z : Float32} (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true)
    (hz : isFinite (ofFloat32 z : Binary32) = true) :
    (ofFloat32 (Float32.fma x y z) : Binary32) =
      ExecFloat.fma (ofFloat32 x : Binary32) (ofFloat32 y) (ofFloat32 z) := by
  apply Configured.Family.toModel_injective
  change toModel (ofFloat32 (Float32.fma x y z) : Binary32) =
    toModel (ExecFloat.fma (ofFloat32 x : Binary32) (ofFloat32 y) (ofFloat32 z))
  rw [Roundoff.toModel_ofFloat32_fma hx hy hz, ← Model.Proof.fma_eq_spec]
  exact (ExecFloat.Binary.toModel_fma (ofFloat32 x : Binary32) (ofFloat32 y) (ofFloat32 z)
    .nearest).symm


/-- The import of a native block dot product is the configured block dot product of the imports
when that one is finite. -/
private theorem ofFloat32_blockDot (a b : ℕ → Float32) (lo hi : ℕ)
    (h : isFinite (blockDot ExecFloat.fma 0 (fun k => (ofFloat32 (a k) : Binary32))
      (fun k => ofFloat32 (b k)) lo hi) = true) :
    (ofFloat32 (blockDot Float32.fma 0 a b lo hi) : Binary32) =
      blockDot ExecFloat.fma 0 (fun k => ofFloat32 (a k)) (fun k => ofFloat32 (b k)) lo hi :=
  map_foldl (p := (isFinite · = true)) (fun x : Float32 => (ofFloat32 x : Binary32))
    (fun _ _ hx => (isFinite_of_isFinite_fma hx).2.2)
    (fun _ _ hx => by
      obtain ⟨ha, hb, hacc⟩ := isFinite_of_isFinite_fma hx
      exact ofFloat32_fma_eq ha hb hacc)
    _ (fun _ => Roundoff.ofFloat32_zero) h

/-- The import of a native blocked dot product with fused multiply-add is the configured blocked
dot product of the imports, when that one is finite. -/
theorem ofFloat32_kernelEntry (a b : ℕ → Float32) (w K : ℕ) (start : Option Float32)
    (hresult : isFinite (kernelEntry ExecFloat.fma (· + ·) 0
      (fun k => (ofFloat32 (a k) : Binary32)) (fun k => ofFloat32 (b k)) w K
      (start.map fun s => ofFloat32 s)) = true) :
    (ofFloat32 (kernelEntry Float32.fma (· + ·) 0 a b w K start) : Binary32) =
      kernelEntry ExecFloat.fma (· + ·) 0 (fun k => ofFloat32 (a k)) (fun k => ofFloat32 (b k)) w
        K (start.map fun s => ofFloat32 s) := by
  have hpartial : ∀ u, isFinite (blockPartial ExecFloat.fma 0
      (fun k => (ofFloat32 (a k) : Binary32)) (fun k => ofFloat32 (b k)) w K u) = true →
      (ofFloat32 (blockPartial Float32.fma 0 a b w K u) : Binary32) =
        blockPartial ExecFloat.fma 0 (fun k => ofFloat32 (a k)) (fun k => ofFloat32 (b k)) w K u :=
    fun u => ofFloat32_blockDot a b _ _
  have hstep : ∀ (x : Float32) (u : ℕ), isFinite ((ofFloat32 x : Binary32) +
      blockPartial ExecFloat.fma 0 (fun k => (ofFloat32 (a k) : Binary32))
        (fun k => ofFloat32 (b k)) w K u) = true →
      (ofFloat32 (x + blockPartial Float32.fma 0 a b w K u) : Binary32) =
        ofFloat32 x + blockPartial ExecFloat.fma 0 (fun k => ofFloat32 (a k))
          (fun k => ofFloat32 (b k)) w K u := by
    intro x u h
    obtain ⟨hx, hu⟩ := ExecFloat.Binary.isFinite_of_isFinite_add h
    have e := hpartial u hu
    rw [← e] at hu ⊢
    exact ExecFloat.Binary.ofFloat32_add_of_isFinite x _
      ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)
      ((ExecFloat.Binary.isFinite_ofFloat32 _).symm.trans hu)
  have hback : ∀ (x : Binary32) (u : ℕ), isFinite (x + blockPartial ExecFloat.fma 0
      (fun k => (ofFloat32 (a k) : Binary32)) (fun k => ofFloat32 (b k)) w K u) = true →
      isFinite x = true :=
    fun _ _ h => (ExecFloat.Binary.isFinite_of_isFinite_add h).1
  cases start with
  | none => exact map_foldl (p := (isFinite · = true)) _ hback hstep _ (hpartial 0) hresult
  | some s => exact map_foldl (p := (isFinite · = true)) _ hback hstep _ (fun _ => rfl) hresult

/-- A native blocked dot product with fused multiply-add in blocks of width `w`, over `K` terms,
whose configured counterpart over the imports is finite, imports within
`((1 + u)^(⌈K / w⌉ + w) - 1) · (|s| + Σ |aₖ| |bₖ|) + (K + ⌈K / w⌉) · (1 + u)^(⌈K / w⌉ + w) · η`
of the exact `s + Σ aₖ bₖ` of the imports, `s` the start value or `0` without one, `u` and `η`
the unit roundoff and the underflow error of binary32. -/
theorem abs_float32_kernelEntry_sub_le (a b : ℕ → Float32) {w : ℕ} (hw : 0 < w) (K : ℕ)
    (start : Option Float32)
    (hresult : isFinite (kernelEntry ExecFloat.fma (· + ·) 0
      (fun k => (ofFloat32 (a k) : Binary32)) (fun k => ofFloat32 (b k)) w K
      (start.map fun s => ofFloat32 s)) = true) :
    |(toModel (ofFloat32 (kernelEntry Float32.fma (· + ·) 0 a b w K start) : Binary32)).toReal -
        ((start.map fun s => (toModel (ofFloat32 s : Binary32)).toReal).getD 0 +
          ∑ k ∈ Finset.range K, (toModel (ofFloat32 (a k) : Binary32)).toReal *
            (toModel (ofFloat32 (b k) : Binary32)).toReal)| ≤
      ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (blockCount w K + w) - 1) *
          ((start.map fun s => |(toModel (ofFloat32 s : Binary32)).toReal|).getD 0 +
            ∑ k ∈ Finset.range K, |(toModel (ofFloat32 (a k) : Binary32)).toReal| *
              |(toModel (ofFloat32 (b k) : Binary32)).toReal|) +
        (K + blockCount w K) * (1 + Model.unitRoundoffAt FloatFormat.binary32) ^
          (blockCount w K + w) * Model.underflowErrorAt FloatFormat.binary32 := by
  have h := abs_kernelEntry_sub_le (fun k => (ofFloat32 (a k) : Binary32))
    (fun k => ofFloat32 (b k)) hw K (start.map fun s => ofFloat32 s) hresult
  simp only [Option.map_map] at h
  rw [ofFloat32_kernelEntry a b w K start hresult]
  exact h

/-- A native ordered sum from a start whose import is zero, in any order, whose configured
counterpart over the imports is finite, imports within `((1 + u) ^ d - 1) · ∑ |xᵢ|` of the sum of
the imports of the entries, `d` the depth of the order's tree. -/
theorem abs_float32_fold_add_sub_sum_le (order : ReduceOrder) (n : Nat) {start : Float32}
    (hstart : (toModel (ofFloat32 start : Binary32)).toReal = 0) (value : Fin n → Float32)
    (hresult : isFinite (order.fold n (· + ·) (ofFloat32 start : Binary32)
      fun i => ofFloat32 (value i)) = true) :
    |(toModel (ofFloat32 (order.fold n (· + ·) start value) : Binary32)).toReal -
        ∑ i, (toModel (ofFloat32 (value i) : Binary32)).toReal| ≤
      ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (order.tree n).depth - 1) *
        ∑ i, |(toModel (ofFloat32 (value i) : Binary32)).toReal| := by
  have h := Roundoff.toReal_ofFloat32_fold_add order n start value hresult
  unfold ExecFloat.Binary.toReal at h
  rw [h]
  exact abs_fold_add_sub_sum_le order n hstart _ hresult

end TorchLean.IEEE754
