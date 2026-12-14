/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.TensorPack

/-!
# Typed context indices

A tape-style graph names its inputs and intermediates by position. `Idx Γ s` is such a name: a
position in the shape context `Γ` with a proof that the entry there has shape `s`, so a node that
reads its `i`th saved tensor keeps the shape invariant that makes it typecheck. The type does not
depend on tensor elements, and the runtime typed graphs, the tape proofs over `ℝ` and over any
`CommSemiring`, and the runtime-approximation graphs all use it.

## Main declarations

- `TorchLean.Idx` and `TorchLean.TensorPack.getIdx`: a typed position and the tensor of a pack at
  it; compiled code reads it by `TensorPack.getIdxFast`, along the pack's cells.
- `TorchLean.Idx.weaken`: the same position in a context extended by more intermediates.
- `TorchLean.Idx.last`: the freshly appended entry of `Γ ++ ss ++ [τ]`.
- `TorchLean.TensorPack.ext_getIdx`: two packs agree when every typed selection agrees.
-/

@[expose] public section

namespace TorchLean

/--
A typed index into a heterogeneous context `Γ`, carrying a proof that the selected entry has the
expected shape `s`.
-/
structure Idx (Γ : List Shape) (s : Shape) where
  /-- Position in the heterogeneous context. -/
  pos : Fin Γ.length
  /-- Proof that the selected context entry has shape `s`. -/
  get_eq : Γ.get pos = s

/--
Read a tensor out of a context at a typed index, casting along the shape equality the index
carries.

The cast is what makes the result `Tensor α s` instead of `Tensor α (Γ.get idx.i)`, so callers
never have to rewrite the ambient shape by hand.
-/
def TensorPack.getIdx {α : Type} [Storage α] {Γ : List Shape} {s : Shape}
    (xs : TensorPack α Γ) (idx : Idx Γ s) : Tensor α s :=
  Tensor.castShape (xs.get idx.pos) idx.get_eq

/-- `getIdx` by recursion on the pack, whose cells hold the shapes, so compiled code reads no shape
list beside the pack. -/
def TensorPack.getIdxFast {α : Type} [Storage α] :
    {Γ : List Shape} → {s : Shape} → TensorPack α Γ → Idx Γ s → Tensor α s
  | _, _, .nil, idx => absurd idx.pos.isLt (Nat.not_lt_zero _)
  | _, _, .cons x _, ⟨⟨0, _⟩, h⟩ => Tensor.castShape x h
  | _, _, .cons _ rest, ⟨⟨i + 1, hi⟩, h⟩ =>
      TensorPack.getIdxFast rest ⟨⟨i, Nat.lt_of_succ_lt_succ hi⟩, h⟩

/-- `@[csimp]` lemma: compiled code reads a typed index of a pack by `getIdxFast`. -/
@[csimp] theorem TensorPack.getIdx_eq_getIdxFast :
    @TensorPack.getIdx = @TensorPack.getIdxFast := by
  funext α storage Γ s xs idx
  revert s
  induction xs with
  | nil => intro s idx; exact absurd idx.pos.isLt (Nat.not_lt_zero _)
  | cons x rest ih =>
      intro s idx
      obtain ⟨⟨i, hi⟩, h⟩ := idx
      cases i with
      | zero => rfl
      | succ i => exact ih _ ⟨⟨i, Nat.lt_of_succ_lt_succ hi⟩, h⟩

namespace Idx

/--
Weaken a typed index when the context is extended by appending more shapes.

If `idx : Idx Γ s`, then `weaken idx rest : Idx (Γ ++ rest) s`.
-/
def weaken {Γ : List Shape} {s : Shape} (idx : Idx Γ s) (rest : List Shape) :
    Idx (Γ ++ rest) s :=
  let i' : Fin (Γ ++ rest).length := ⟨idx.pos.1, by
    simpa [List.length_append] using
      Nat.lt_of_lt_of_le idx.pos.2 (Nat.le_add_right Γ.length rest.length)⟩
  have hget : (Γ ++ rest).get i' = s := by
    simpa only [List.get_eq_getElem, i', List.getElem_append_left idx.pos.isLt] using idx.get_eq
  ⟨i', hget⟩

/-- The same position in a context that `Γ` is a prefix of. Inlined: compiled code keeps the
position and builds neither context. -/
@[inline] def ofPrefix {Γ Γ' : List Shape} {s : Shape} (h : Γ <+: Γ') (idx : Idx Γ s) : Idx Γ' s :=
  ⟨⟨idx.pos.val, Nat.lt_of_lt_of_le idx.pos.isLt h.length_le⟩, by
    rw [List.get_eq_getElem, ← h.getElem idx.pos.isLt, ← List.get_eq_getElem]
    exact idx.get_eq⟩

/--
Typed index for the last element of an appended shape list.

`Idx.last` is the canonical index of `τ` in `Γ ++ ss ++ [τ]`.
-/
def last {Γ : List Shape} {ss : List Shape} {τ : Shape} : Idx (Γ ++ ss ++ [τ]) τ :=
  ⟨⟨(Γ ++ ss).length, by
      simp [List.length_append]⟩, by
    simp [List.append_assoc]⟩

end Idx

end TorchLean

namespace TorchLean.TensorPack

/-- Two packs agree when every typed tensor selection agrees. -/
theorem ext_getIdx {α : Type} [Storage α] {shapes : List Shape}
    {a b : TensorPack α shapes} (h : ∀ {shape : Shape} (index : Idx shapes shape),
      getIdx a index = getIdx b index) : a = b := by
  induction shapes with
  | nil => cases a; cases b; rfl
  | cons shape shapes ih =>
    cases a with
    | cons x xs =>
      cases b with
      | cons y ys =>
        have head : x = y := h ⟨0, rfl⟩
        have tail : xs = ys := ih (fun index => h ⟨index.pos.succ, index.get_eq⟩)
        rw [head, tail]

end TorchLean.TensorPack
