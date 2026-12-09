/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Flatten
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Movement.SpecialForms
public import TorchLean.Tensor.Rep.Segment
public import TorchLean.Tensor.Rep.Traversal.Sequence
public import TorchLean.Tensor.ShapeChange.Flatten

/-!
# Concatenation along an axis and the flat concat layout

Three facts connect shaped concatenation with the CROWN concat layout.

- `Tensor.cat_eq_concatAxis`: concatenating along `dim` (`Tensor.cat`) is the concatenation of the
  family along the axis after the axes before `dim` (`Tensor.concatAxis`), the form the layout
  reads.
- `CatLayout.flatten_concatAxis`: flattening that concatenation gives the layout's flat
  concatenation `CatLayout.cat`.
- `catValues?_flatten`: the checked flat concatenation of a layout accepts every shaped
  family with that layout and returns its flattened concatenation.
-/

@[expose] public section

namespace TorchLean.Tensor

/-- Suppose `xs i` has extent `sizes i` along axis `dim` and the extents of `s` elsewhere, the
extents `sizes` are listed by `lengths`, and replacing axis `dim` of `s` by any `n` gives
`leading ++ n :: trailing` with `leading` of length `dim`. Then `Tensor.cat dim sizes xs` is, as a
`SomeTensor`, the concatenation `Tensor.concatAxis leading trailing lengths` of the family along
the axis after `leading`. -/
theorem cat_eq_concatAxis {α : Type} [Storage α] {s : Shape} (dim : Fin s.rank) {k : Nat}
    (sizes : Fin k → Nat) (xs : (i : Fin k) → Tensor α (s.set dim (sizes i)))
    (out : Shape) (hout : out = s.set dim (∑ i, sizes i)) (leading trailing : Shape)
    (lengths : List Nat) (hk : k = lengths.length)
    (hsizes : ∀ i, sizes i = lengths.get (i.cast hk))
    (hs : ∀ n, s.set dim n = leading ++ n :: trailing) (hlead : leading.length = dim) :
    (⟨out, Tensor.cat dim sizes xs out hout⟩ : SomeTensor α) =
      ⟨_, Tensor.concatAxis leading trailing lengths fun i =>
        Tensor.castShape (xs (i.cast hk.symm)) ((hs _).trans (by rw [hsizes]; rfl))⟩ := by
  have hdim : dim.val < s.length := dim.isLt.trans_eq s.rank_eq_length
  obtain ⟨rfl, rfl⟩ : leading = s.take dim ∧ trailing = s.drop (dim + 1) := by
    obtain ⟨h₁, h₂⟩ := List.append_inj ((hs 0).symm.trans (List.set_eq_take_cons_drop 0 hdim))
      (by simp [hlead, hdim.le])
    exact ⟨h₁, (List.cons.inj h₂).2⟩
  obtain rfl : lengths = List.ofFn sizes :=
    List.ext_get (by simp [hk]) fun n h₁ h₂ => by rw [List.get_ofFn, hsizes]; rfl
  rw [Tensor.cat]
  exact SomeTensor.ofTensor_castShape _ _

end TorchLean.Tensor

namespace TorchLean.CROWN.CatLayout

/-- Flattening shaped concatenation gives exactly the CROWN layout's flat concatenation. -/
theorem flatten_concatAxis {α : Type} [Storage α] (layout : CROWN.CatLayout)
    (values : (parent : Fin layout.lengths.length) → Tensor α (layout.parentShape parent)) :
    Tensor.reshape
        (Tensor.concatAxis layout.leading layout.trailing layout.lengths
          values) [_] (Shape.size_vector _).symm =
      layout.cat (fun parent => Tensor.reshape (values parent) [_]
          (Shape.size_vector _).symm) := by
  apply Tensor.ext_vector
  intro index
  rw [CROWN.CatLayout.cat]
  erw [Tensor.getScalar_ofFn]
  rw [Tensor.getScalar_reshape_equivFin, Tensor.getScalar_reshape_equivFin]
  simp only [Tensor.concatAxis, Tensor.get_ofCoordFn]
  let parentEquiv (parent : Fin layout.lengths.length) :=
    Shape.Coord.equivFin (layout.parentShape parent)
  let source :=
    (Shape.Coord.concatEquiv
      layout.leading layout.trailing layout.lengths).symm
      ((Shape.Coord.equivFin layout.outputShape).symm index)
  change values source.1 source.2 =
    values source.1 ((parentEquiv source.1).symm (parentEquiv source.1 source.2))
  exact (congrArg (values source.1)
    ((parentEquiv source.1).symm_apply_apply source.2)).symm

end TorchLean.CROWN.CatLayout

namespace TorchLean.CROWN.Graph
open TorchLean.Tensor

end TorchLean.CROWN.Graph

namespace TorchLean.CROWN.CatLayout

/-- Checked flat concatenation accepts every shaped family with the layout's parent shapes and
returns the flattened `Tensor.concatAxis` of the family. -/
theorem catValues?_flatten {α : Type} [Storage α]
    (layout : CROWN.CatLayout)
    (values : (parent : Fin layout.lengths.length) → Tensor α (layout.parentShape parent)) :
    CatLayout.catValues? layout
        (Array.ofFn fun parent =>
          ⟨(layout.parentShape parent).size,
            Tensor.reshape (values parent) [_] (Shape.size_vector _).symm⟩) =
      some
        ⟨layout.outputShape.size,
          Tensor.reshape
              (Tensor.concatAxis layout.leading layout.trailing layout.lengths
              values) [_] (Shape.size_vector _).symm⟩ := by
  have hsequence (f : Fin layout.lengths.length → FlatTensor α) :
      Tensor.sequenceFinM (fun parent => some (f parent)) = some f :=
    Tensor.sequenceFinM_pure f
  simp only [CatLayout.catValues?, Array.size_ofFn, beq_self_eq_true,
    ↓reduceIte, Array.getElem?_ofFn, Fin.isLt]
  erw [hsequence]
  simp [← CROWN.CatLayout.flatten_concatAxis]
  rfl

end TorchLean.CROWN.CatLayout
