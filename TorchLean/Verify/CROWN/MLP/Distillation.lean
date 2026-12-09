/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.MLP

/-!
# Distillation certificates for two-layer MLPs

A student network matches a teacher network up to `eps` on an input box `xB` when
`|T(x)ᵢ - S(x)ᵢ| ≤ eps` for every `x` in `xB` and every output coordinate `i`, where `T` and `S`
are `MLP.forward` of their layers. We check this over `ℝ` by bounding both networks with
`MLP.boundIBP`, subtracting the output boxes with `Box.sub` and testing that the difference box
lies in `[-eps, eps]`. Soundness follows from `MLP.boundIBP_sound` and `Box.sub_encloses`.

We wrote the check by hand, and it is coarse. The two output boxes come from separate IBP runs, so
the subtraction treats the two outputs as independent although both networks read the same `x`.
If the student is the teacher and an output box is `[0, 1]`, the difference box is `[-1, 1]` and
the check needs `eps ≥ 1`, where the true gap is `0`.

The teacher and the student share their input and output widths and may have different hidden
widths. The containment step, `abs_sub_le_of_boxWithinAbs_sub`, takes any two enclosures of the
same width, so another pair of sound bound producers reuses it.

Main declarations: `WithinAbs`, `isWithinAbs`, `abs_sub_le_of_boxWithinAbs_sub`,
`isWithinTolerance`, `isWithinTolerance_sound`.
-/

@[expose] public section

namespace TorchLean.CROWN.Distillation

open Tensor

/-! ## Boxes within `[-eps, eps]` -/

end TorchLean.CROWN.Distillation

namespace TorchLean.CROWN.Box

/-- Every coordinate of the box `B` lies in `[-eps, eps]`: `-eps ≤ B.loᵢ` and `B.hiᵢ ≤ eps`. -/
def WithinAbs {n : Nat} (B : Box ℝ (.dim n .scalar)) (eps : ℝ) : Prop :=
  ∀ i : Fin n, (-eps ≤ B.lo.getScalar i) ∧ (B.hi.getScalar i ≤ eps)

/-- Classical `Bool` decision of `WithinAbs B eps`. It is noncomputable because the carrier is
`ℝ`, and it is the reference checker that soundness statements refer to. -/
noncomputable def isWithinAbs {n : Nat} (B : Box ℝ (.dim n .scalar)) (eps : ℝ) : Bool := by
  classical
  exact decide (Box.WithinAbs (n := n) B eps)

/-- `isWithinAbs B eps` returns `true` exactly when `WithinAbs B eps` holds. -/
theorem isWithinAbs_iff {n : Nat} {B : Box ℝ (.dim n .scalar)} {eps : ℝ} :
    Box.isWithinAbs (n := n) B eps = true ↔ Box.WithinAbs (n := n) B eps := by
  classical
  simp [Box.isWithinAbs, decide_eq_true_eq]

end TorchLean.CROWN.Box

namespace TorchLean.CROWN.Distillation
open Tensor

/-- A box of width `n` inside `[-eps, eps]` bounds every value it encloses: `|f i| ≤ eps` for every
`i < n`. -/
theorem abs_le_of_boxWithinAbs {n : Nat} {B : FlatBox ℝ} {f : Nat → ℝ} {eps : ℝ}
    (hB : Directed.RowEncloses B n f) (hW : Box.WithinAbs B.box eps) (i : Fin n) :
    |f i.val| ≤ eps := by
  obtain ⟨d, lo, hi⟩ := B
  obtain ⟨hd, hf⟩ := hB
  obtain rfl : d = n := hd
  have hfi := hf i
  have hWi := hW i
  simp only [Tensor.getAtOrZero_eq_getScalar, LawfulBoundOps.toReal, id_eq]
    at hfi hWi
  exact abs_le.mpr ⟨hWi.1.trans hfi.1, hfi.2.trans hWi.2⟩

/-- If the vector box `tB` encloses the first `n` values of `f`, the box `sB` those of `g`, and the
difference box `tB.sub sB` lies in `[-eps, eps]`, then `|f i - g i| ≤ eps` for every `i < n`. It
applies to any two enclosures of the same width, whatever produced them. -/
theorem abs_sub_le_of_boxWithinAbs_sub {n : Nat} {tB sB : Box ℝ (.dim n .scalar)} {f g : Nat → ℝ}
    {eps : ℝ} (ht : Directed.RowEncloses ⟨n, tB⟩ n f) (hs : Directed.RowEncloses ⟨n, sB⟩ n g)
    (hW : Box.isWithinAbs (tB.sub sB) eps = true) (i : Fin n) :
    |f i.val - g i.val| ≤ eps :=
  abs_le_of_boxWithinAbs (Box.sub_encloses ht hs) (Box.isWithinAbs_iff.mp hW) i

/-! ## Distillation certificate for two-layer MLPs -/

end TorchLean.CROWN.Distillation

namespace TorchLean.CROWN.MLP

open Tensor

/-- The IBP output box of a two-layer MLP encloses its output coordinates. -/
theorem rowEncloses_boundIBP {inDim hidDim outDim : Nat}
    (l1 : Linear ℝ inDim hidDim) (l2 : Linear ℝ hidDim outDim) {xB : Box ℝ (.dim inDim .scalar)}
    {x : Tensor ℝ [inDim]} (hx : Box.Contains (α := ℝ) xB x) :
    Directed.RowEncloses ⟨outDim, boundIBP (α := ℝ) l1 l2 xB⟩
      outDim fun j => getAtOrZero (TorchLean.MLP.forward (α := ℝ) l1 l2 x) [j] := by
  have hc : ∀ j : Fin outDim,
      getScalar (boundIBP (α := ℝ) l1 l2 xB).lo j ≤
          getScalar (TorchLean.MLP.forward (α := ℝ) l1 l2 x) j ∧
        getScalar (TorchLean.MLP.forward (α := ℝ) l1 l2 x) j ≤
          getScalar (boundIBP (α := ℝ) l1 l2 xB).hi j :=
    boundIBP_sound l1 l2 xB x hx
  refine ⟨rfl, fun j => ?_⟩
  simpa only [Tensor.getAtOrZero_eq_getScalar, LawfulBoundOps.toReal,
    instLawfulBoundOpsReal, id_eq] using hc j

end TorchLean.CROWN.MLP

namespace TorchLean.CROWN.Distillation

open Tensor

/-- Real-valued reference checker: it returns `true` exactly when the IBP output boxes of the
teacher `t1, t2` and the student `s1, s2` on `xB`, subtracted with `Box.sub`, lie in `[-eps, eps]`
in every coordinate. The two networks share their input and output widths, and each has its own
hidden width. -/
noncomputable def isWithinTolerance {inDim teacherHidden studentHidden outDim : Nat}
    (t1 : Linear ℝ inDim teacherHidden) (t2 : Linear ℝ teacherHidden outDim)
    (s1 : Linear ℝ inDim studentHidden) (s2 : Linear ℝ studentHidden outDim)
    (xB : Box ℝ (.dim inDim .scalar))
    (eps : ℝ) : Bool :=
  let tB := MLP.boundIBP (α := ℝ) t1 t2 xB
  let sB := MLP.boundIBP (α := ℝ) s1 s2 xB
  Box.isWithinAbs (tB.sub sB) eps

/-- If `isWithinTolerance t1 t2 s1 s2 xB eps = true`, then every `x` in `xB` and every output
coordinate `i` satisfy `|T(x)ᵢ - S(x)ᵢ| ≤ eps`, where `T` and `S` are `MLP.forward` of the
teacher's and the student's layers. -/
theorem isWithinTolerance_sound {inDim teacherHidden studentHidden outDim : Nat}
    (t1 : Linear ℝ inDim teacherHidden) (t2 : Linear ℝ teacherHidden outDim)
    (s1 : Linear ℝ inDim studentHidden) (s2 : Linear ℝ studentHidden outDim)
    (xB : Box ℝ (.dim inDim .scalar))
    (eps : ℝ)
    (hcheck : isWithinTolerance t1 t2 s1 s2 xB eps = true) :
    ∀ x : Tensor ℝ [inDim],
      Box.Contains (α := ℝ) xB x →
      ∀ i : Fin outDim,
        |getScalar (TorchLean.MLP.forward (α := ℝ) t1 t2 x -
          TorchLean.MLP.forward (α := ℝ) s1 s2 x) i| ≤ eps := by
  intro x hx i
  simpa only [Tensor.getAtOrZero_eq_getScalar, getScalar_sub] using
    abs_sub_le_of_boxWithinAbs_sub (MLP.rowEncloses_boundIBP t1 t2 hx)
      (MLP.rowEncloses_boundIBP s1 s2 hx) hcheck i

end TorchLean.CROWN.Distillation
