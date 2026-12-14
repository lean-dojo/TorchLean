/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Shape

/-!
# The common broadcast shape of two operands

`Shape.CanBroadcastTo source target` asks whether one shape expands to a given target. A binary
operation has two operands and no target: its result has the least shape that both operands
broadcast to, which `Shape.broadcastShape? s₁ s₂` computes. It aligns the shapes at their trailing
axes, as `torch.broadcast_shapes` does, keeps the outer extents of the longer shape, and combines
each aligned pair of extents with `Shape.broadcastExtent?`: equal extents stay, and an extent `1`
takes the other one. A `1` against a `0` therefore gives `0`, as in torch 2.8.0, where "the max of
the sizes" would give `1`. Two aligned extents that differ with neither equal to `1` give `none`.

`broadcastShape?_canBroadcastTo` proves that both operands broadcast to the result, and
`broadcastShape?_least` that every shape both operands broadcast to is a target of the result. When
one operand broadcasts to the other, the other is the result (`broadcastShape?_of_canBroadcastTo`).
The IR's matrix product computes its batch shape with the same recursion, `Shape.broadcastRev?` on
the reversed batch axes.

`CommonBroadcast s₁ s₂ t` states `broadcastShape? s₁ s₂ = some t` as a class with the output `t`,
so instance search computes the result shape of `nn.functional.add` and `nn.functional.mul` from
the operand shapes. Its instances read literal and symbolic shapes one outer axis at a time: the
outer axes of the longer operand (`CommonBroadcast.Leading`), then the aligned axes of equal rank
(`CommonBroadcast.Aligned`), so the proof of a broadcast of rank `r` has `r` steps and instance
search's size limit does not depend on the rank. The instances `dimLeft`, `dimRight` and `dimDim`,
of lower priority, extend a broadcast of tails that a hypothesis supplies, at a cost quadratic in
the rank. A computed operand shape such as `batch ++ suffix` is out of their reach, and the call
site supplies `CommonBroadcast.ofCanBroadcastTo`. Every instance names the same `t`, the value of
`broadcastShape?`.
-/

@[expose] public section

namespace TorchLean.Shape

/-- The extent of two aligned axes after broadcasting: their common extent, or the other extent
when one of them is `1`, and `none` when they differ and neither is `1`. -/
def broadcastExtent? (a b : Nat) : Option Nat :=
  if a = b then some a else if a = 1 then some b else if b = 1 then some a else none

/-- The broadcast of two shapes written innermost axis first, as `List.reverse` lists them. Aligned
extents combine by `broadcastExtent?`, and the longer list keeps its remaining extents. -/
def broadcastRev? : List Nat → List Nat → Option (List Nat)
  | [], bs => some bs
  | a :: as, [] => some (a :: as)
  | a :: as, b :: bs =>
      (broadcastRev? as bs).bind fun rest => (broadcastExtent? a b).map (· :: rest)

/-- The least shape that `s₁` and `s₂` both broadcast to, with the axes aligned at the trailing
end, or `none` when two aligned extents differ and neither is `1`. -/
def broadcastShape? (s₁ s₂ : Shape) : Option Shape :=
  (broadcastRev? s₁.reverse s₂.reverse).map List.reverse

theorem broadcastExtent?_self (a : Nat) : broadcastExtent? a a = some a := by
  simp [broadcastExtent?]

theorem broadcastExtent?_one_left (b : Nat) : broadcastExtent? 1 b = some b := by
  unfold broadcastExtent?
  split_ifs <;> simp_all

theorem broadcastExtent?_one_right (a : Nat) : broadcastExtent? a 1 = some a := by
  unfold broadcastExtent?
  split_ifs <;> simp_all

theorem broadcastExtent?_comm (a b : Nat) : broadcastExtent? a b = broadcastExtent? b a := by
  unfold broadcastExtent?
  by_cases hab : a = b
  · subst hab
    rfl
  · have hba : ¬b = a := fun h => hab h.symm
    by_cases ha : a = 1 <;> by_cases hb : b = 1 <;> simp_all

/-- Each extent of a successful combination is the result or `1`. -/
theorem broadcastExtent?_spec {a b c : Nat} (h : broadcastExtent? a b = some c) :
    (a = c ∨ a = 1) ∧ (b = c ∨ b = 1) := by
  unfold broadcastExtent? at h
  split_ifs at h <;> cases h <;> omega

/-- If `a` and `b` each equal `c` or `1`, their combination succeeds and is `c` or `1`. -/
theorem broadcastExtent?_least {a b c : Nat} (ha : a = c ∨ a = 1) (hb : b = c ∨ b = 1) :
    ∃ d, broadcastExtent? a b = some d ∧ (d = c ∨ d = 1) := by
  unfold broadcastExtent?
  split_ifs <;> simp <;> omega

/-- Appending one axis on each side compares the appended extents and the shapes before them. -/
theorem canBroadcastTo_append_singleton_iff {s t : Shape} {a b : Nat} :
    CanBroadcastTo (s ++ [a]) (t ++ [b]) ↔ (a = b ∨ a = 1) ∧ CanBroadcastTo s t := by
  induction t generalizing s with
  | scalar =>
      cases s with
      | scalar =>
          show CanBroadcastTo (.dim a .scalar) (.dim b .scalar) ↔ _
          rw [canBroadcastTo_dim_dim_of_rank_eq rfl]
      | dim x s =>
          show CanBroadcastTo (.dim x (s ++ [a])) (.dim b .scalar) ↔ _
          rw [canBroadcastTo_dim_dim_of_rank_ne (by simp [Shape.rank_eq_length])]
          simp
  | dim y t ih =>
      cases s with
      | scalar =>
          show CanBroadcastTo (.dim a .scalar) (.dim y (t ++ [b])) ↔ _
          rw [canBroadcastTo_dim_dim_of_rank_ne (by simp [Shape.rank_eq_length]),
            canBroadcastTo_scalar_dim]
          exact ih (s := .scalar)
      | dim x s =>
          show CanBroadcastTo (.dim x (s ++ [a])) (.dim y (t ++ [b])) ↔ _
          by_cases hRank : s.rank = t.rank
          · rw [canBroadcastTo_dim_dim_of_rank_eq (s := s ++ [a]) (t := t ++ [b])
              (by simp [hRank]), canBroadcastTo_dim_dim_of_rank_eq hRank, ih]
            exact and_left_comm
          · rw [canBroadcastTo_dim_dim_of_rank_ne (s := s ++ [a]) (t := t ++ [b])
              (by simp [hRank]), canBroadcastTo_dim_dim_of_rank_ne hRank]
            exact ih (s := .dim x s)

theorem broadcastRev?_comm (as bs : List Nat) : broadcastRev? as bs = broadcastRev? bs as := by
  induction as generalizing bs with
  | nil => cases bs <;> rfl
  | cons a as ih =>
      cases bs with
      | nil => rfl
      | cons b bs => simp only [broadcastRev?, ih bs, broadcastExtent?_comm a b]

/-- Both reversed operands broadcast to the reversed result. -/
theorem broadcastRev?_canBroadcastTo {as bs cs : List Nat} (h : broadcastRev? as bs = some cs) :
    CanBroadcastTo as.reverse cs.reverse ∧ CanBroadcastTo bs.reverse cs.reverse := by
  induction as generalizing bs cs with
  | nil =>
      simp only [broadcastRev?, Option.some.injEq] at h
      subst h
      exact ⟨scalar_canBroadcastTo _, CanBroadcastTo.refl _⟩
  | cons a as ih =>
      cases bs with
      | nil =>
          simp only [broadcastRev?, Option.some.injEq] at h
          subst h
          exact ⟨CanBroadcastTo.refl _, scalar_canBroadcastTo _⟩
      | cons b bs =>
          simp only [broadcastRev?, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
          obtain ⟨rest, hrest, c, hc, rfl⟩ := h
          obtain ⟨hl, hr⟩ := ih hrest
          obtain ⟨ha, hb⟩ := broadcastExtent?_spec hc
          simp only [List.reverse_cons]
          exact ⟨canBroadcastTo_append_singleton_iff.mpr ⟨ha, hl⟩,
            canBroadcastTo_append_singleton_iff.mpr ⟨hb, hr⟩⟩

/-- If both reversed operands broadcast to `u`, the combination succeeds with a result whose
reverse broadcasts to `u`. -/
theorem broadcastRev?_least {as bs : List Nat} {u : Shape} (ha : CanBroadcastTo as.reverse u)
    (hb : CanBroadcastTo bs.reverse u) :
    ∃ cs, broadcastRev? as bs = some cs ∧ CanBroadcastTo cs.reverse u := by
  induction as generalizing bs u with
  | nil => exact ⟨bs, rfl, hb⟩
  | cons a as ih =>
      cases bs with
      | nil => exact ⟨a :: as, rfl, ha⟩
      | cons b bs =>
          have hu : u ≠ [] := by
            rintro rfl
            have := ha.rank_le
            simp [Shape.rank_eq_length] at this
          obtain ⟨u, c, rfl⟩ : ∃ u' c, u = u' ++ [c] :=
            ⟨u.dropLast, u.getLast hu, (List.dropLast_append_getLast hu).symm⟩
          simp only [List.reverse_cons] at ha hb
          obtain ⟨hac, hau⟩ := canBroadcastTo_append_singleton_iff.mp ha
          obtain ⟨hbc, hbu⟩ := canBroadcastTo_append_singleton_iff.mp hb
          obtain ⟨rest, hrest, hrestu⟩ := ih hau hbu
          obtain ⟨d, hd, hdc⟩ := broadcastExtent?_least hac hbc
          refine ⟨d :: rest, by simp [broadcastRev?, hrest, hd], ?_⟩
          rw [List.reverse_cons]
          exact canBroadcastTo_append_singleton_iff.mpr ⟨hdc, hrestu⟩

/-- If the reverse of `as` broadcasts to the reverse of `bs`, the combination is `bs`. -/
theorem broadcastRev?_of_canBroadcastTo {as bs : List Nat}
    (h : CanBroadcastTo as.reverse bs.reverse) : broadcastRev? as bs = some bs := by
  induction as generalizing bs with
  | nil => rfl
  | cons a as ih =>
      cases bs with
      | nil =>
          have := h.rank_le
          simp [Shape.rank_eq_length] at this
      | cons b bs =>
          simp only [List.reverse_cons] at h
          obtain ⟨hab, hrest⟩ := canBroadcastTo_append_singleton_iff.mp h
          have hc : broadcastExtent? a b = some b := by
            rcases hab with rfl | rfl
            · exact broadcastExtent?_self a
            · exact broadcastExtent?_one_left b
          simp [broadcastRev?, ih hrest, hc]

/-- Appending one innermost-first extent to equally long lists combines the two new extents. -/
theorem broadcastRev?_append_singleton {as bs : List Nat} (h : as.length = bs.length)
    (a b : Nat) :
    broadcastRev? (as ++ [a]) (bs ++ [b]) =
      (broadcastRev? as bs).bind fun rest => (broadcastExtent? a b).map (rest ++ [·]) := by
  induction as generalizing bs with
  | nil =>
      cases bs with
      | nil => cases hab : broadcastExtent? a b <;> simp [broadcastRev?, hab]
      | cons => simp at h
  | cons x as ih =>
      cases bs with
      | nil => simp at h
      | cons y bs =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at h
          simp only [List.cons_append, broadcastRev?, ih h]
          cases broadcastRev? as bs <;> cases broadcastExtent? x y <;>
            cases broadcastExtent? a b <;> simp

/-- An extent appended to the longer innermost-first list is kept. -/
theorem broadcastRev?_append_singleton_left {as bs : List Nat} (h : bs.length ≤ as.length)
    (a : Nat) : broadcastRev? (as ++ [a]) bs = (broadcastRev? as bs).map (· ++ [a]) := by
  induction as generalizing bs with
  | nil =>
      cases bs with
      | nil => simp [broadcastRev?]
      | cons => simp at h
  | cons x as ih =>
      cases bs with
      | nil => simp [broadcastRev?]
      | cons y bs =>
          simp only [List.length_cons, Nat.add_le_add_iff_right] at h
          simp only [List.cons_append, broadcastRev?, ih h]
          cases broadcastRev? as bs <;> cases broadcastExtent? x y <;> simp

/-- Both operands broadcast to the common broadcast shape. -/
theorem broadcastShape?_canBroadcastTo {s₁ s₂ t : Shape} (h : broadcastShape? s₁ s₂ = some t) :
    CanBroadcastTo s₁ t ∧ CanBroadcastTo s₂ t := by
  simp only [broadcastShape?, Option.map_eq_some_iff] at h
  obtain ⟨cs, hcs, rfl⟩ := h
  simpa using broadcastRev?_canBroadcastTo hcs

/-- The common broadcast shape exists whenever the operands broadcast to a common shape `u`, and it
broadcasts to `u`: it is the least common target. -/
theorem broadcastShape?_least {s₁ s₂ u : Shape} (h₁ : CanBroadcastTo s₁ u)
    (h₂ : CanBroadcastTo s₂ u) : ∃ t, broadcastShape? s₁ s₂ = some t ∧ CanBroadcastTo t u := by
  obtain ⟨cs, hcs, hu⟩ := broadcastRev?_least (as := s₁.reverse) (bs := s₂.reverse)
    (by simpa using h₁) (by simpa using h₂)
  exact ⟨cs.reverse, by simp [broadcastShape?, hcs], hu⟩

theorem broadcastShape?_comm (s₁ s₂ : Shape) : broadcastShape? s₁ s₂ = broadcastShape? s₂ s₁ := by
  simp only [broadcastShape?, broadcastRev?_comm s₁.reverse]

/-- When `s₁` broadcasts to `s₂`, the common broadcast shape is `s₂`. -/
theorem broadcastShape?_of_canBroadcastTo {s₁ s₂ : Shape} (h : CanBroadcastTo s₁ s₂) :
    broadcastShape? s₁ s₂ = some s₂ := by
  simp [broadcastShape?, broadcastRev?_of_canBroadcastTo (as := s₁.reverse) (bs := s₂.reverse)
    (by simpa using h)]

theorem broadcastShape?_self (s : Shape) : broadcastShape? s s = some s :=
  broadcastShape?_of_canBroadcastTo (CanBroadcastTo.refl s)

/-- Outer axes of equal-rank shapes combine their extents. -/
theorem broadcastShape?_dim_dim {m n : Nat} {s₁ s₂ : Shape} (h : s₁.rank = s₂.rank) :
    broadcastShape? (.dim m s₁) (.dim n s₂) =
      (broadcastShape? s₁ s₂).bind fun t => (broadcastExtent? m n).map (.dim · t) := by
  have hlen : s₁.reverse.length = s₂.reverse.length := by
    simpa [Shape.rank_eq_length] using h
  simp only [broadcastShape?, List.reverse_cons, broadcastRev?_append_singleton hlen]
  cases broadcastRev? s₁.reverse s₂.reverse <;> cases broadcastExtent? m n <;> simp

/-- The outer axis of the strictly longer shape is kept. -/
theorem broadcastShape?_dim_left {m : Nat} {s₁ s₂ : Shape} (h : s₂.rank ≤ s₁.rank) :
    broadcastShape? (.dim m s₁) s₂ = (broadcastShape? s₁ s₂).map (.dim m) := by
  have hlen : s₂.reverse.length ≤ s₁.reverse.length := by
    simpa [Shape.rank_eq_length] using h
  simp only [broadcastShape?, List.reverse_cons, broadcastRev?_append_singleton_left hlen]
  cases broadcastRev? s₁.reverse s₂.reverse <;> simp

/-!
### Instance search for the common broadcast shape
-/

/-- `s₁` has at most as many axes as `s₂`, found by instance search one outer axis at a time. -/
class RankLE (s₁ s₂ : Shape) : Prop where
  /-- The rank inequality. -/
  le : s₁.rank ≤ s₂.rank

instance RankLE.scalar (s : Shape) : RankLE .scalar s := ⟨Nat.zero_le _⟩

instance RankLE.dim {m n : Nat} {s₁ s₂ : Shape} [h : RankLE s₁ s₂] :
    RankLE (.dim m s₁) (.dim n s₂) :=
  ⟨by simpa [Shape.rank_cons] using h.le⟩

instance RankLE.refl (s : Shape) : RankLE s s := ⟨Nat.le_refl _⟩

/-- `k` is the extent of two aligned axes of extents `m` and `n` after broadcasting
(`broadcastExtent? m n = some k`). -/
class CommonExtent (m n : Nat) (k : outParam Nat) : Prop where
  /-- `k` is the value of `broadcastExtent?`. -/
  eq : broadcastExtent? m n = some k

instance CommonExtent.oneLeft (n : Nat) : CommonExtent 1 n n := ⟨broadcastExtent?_one_left n⟩

instance CommonExtent.oneRight (m : Nat) : CommonExtent m 1 m := ⟨broadcastExtent?_one_right m⟩

instance CommonExtent.self (n : Nat) : CommonExtent n n n := ⟨broadcastExtent?_self n⟩

/-- `t` is the common broadcast shape of `s₁` and `s₂` (`broadcastShape? s₁ s₂ = some t`). Instance
search computes `t` from the operand shapes. -/
class CommonBroadcast (s₁ s₂ : Shape) (t : outParam Shape) : Prop where
  /-- `t` is the value of `broadcastShape?`. -/
  eq : broadcastShape? s₁ s₂ = some t

namespace CommonBroadcast

variable {s₁ s₂ t : Shape}

/-- The first operand broadcasts to the common shape. -/
theorem left (h : CommonBroadcast s₁ s₂ t) : CanBroadcastTo s₁ t :=
  (broadcastShape?_canBroadcastTo h.eq).1

/-- The second operand broadcasts to the common shape. -/
theorem right (h : CommonBroadcast s₁ s₂ t) : CanBroadcastTo s₂ t :=
  (broadcastShape?_canBroadcastTo h.eq).2

/-- Every shape that both operands broadcast to is a target of the common shape. -/
theorem least (h : CommonBroadcast s₁ s₂ t) {u : Shape} (h₁ : CanBroadcastTo s₁ u)
    (h₂ : CanBroadcastTo s₂ u) : CanBroadcastTo t u := by
  obtain ⟨t', ht', htu⟩ := broadcastShape?_least h₁ h₂
  rw [h.eq, Option.some.injEq] at ht'
  exact ht' ▸ htu

/-- When `s₁` broadcasts to `s₂`, the common shape is `s₂`. Call sites whose shapes instance
search cannot read, such as `batch ++ suffix`, supply this. -/
theorem ofCanBroadcastTo (h : CanBroadcastTo s₁ s₂) : CommonBroadcast s₁ s₂ s₂ :=
  ⟨broadcastShape?_of_canBroadcastTo h⟩

/-- When `s₂` broadcasts to `s₁`, the common shape is `s₁`. -/
theorem ofCanBroadcastTo' (h : CanBroadcastTo s₂ s₁) : CommonBroadcast s₁ s₂ s₁ :=
  ⟨(broadcastShape?_comm s₁ s₂).trans (broadcastShape?_of_canBroadcastTo h)⟩

/-- `t` is the common broadcast shape of `s₁` and `s₂`, which have the same rank, combined axis
by axis (`CommonExtent`). Instance search proves it in one step per axis. -/
class Aligned (s₁ s₂ : Shape) (t : outParam Shape) : Prop where
  /-- The operands have the same rank. -/
  rank_eq : s₁.rank = s₂.rank
  /-- `t` is the value of `broadcastShape?`. -/
  eq : broadcastShape? s₁ s₂ = some t

/-- `t` is the common broadcast shape of `s₁` and the operand `s₂` of at most its rank: the outer
axes of `s₁` beyond `s₂`'s rank, then the aligned axes. Instance search proves it in one step per
axis, so the proof of a broadcast between ranks `r₁ ≥ r₂` has `r₁` steps. -/
class Leading (s₁ s₂ : Shape) (t : outParam Shape) : Prop where
  /-- The second operand has at most the rank of the first. -/
  rank_le : s₂.rank ≤ s₁.rank
  /-- `t` is the value of `broadcastShape?`. -/
  eq : broadcastShape? s₁ s₂ = some t

instance Aligned.scalar : Aligned .scalar .scalar .scalar := ⟨rfl, broadcastShape?_self _⟩

/-- Outer axes of equal-rank operands combine their extents. -/
instance Aligned.dim {m n k : Nat} [extent : CommonExtent m n k] [tail : Aligned s₁ s₂ t] :
    Aligned (.dim m s₁) (.dim n s₂) (.dim k t) :=
  ⟨by simp only [rank_cons, tail.rank_eq],
    by rw [broadcastShape?_dim_dim tail.rank_eq, tail.eq, extent.eq]; rfl⟩

/-- Operands of equal rank are aligned from the first axis on. -/
instance (priority := high) Leading.aligned [aligned : Aligned s₁ s₂ t] : Leading s₁ s₂ t :=
  ⟨aligned.rank_eq ▸ Nat.le_refl _, aligned.eq⟩

/-- A longer first operand keeps its outer axis. -/
instance Leading.dim {m : Nat} [tail : Leading s₁ s₂ t] : Leading (.dim m s₁) s₂ (.dim m t) :=
  ⟨by simpa only [rank_cons] using Nat.le_succ_of_le tail.rank_le,
    by rw [broadcastShape?_dim_left tail.rank_le, tail.eq]; rfl⟩

/-- A longer first operand keeps its outer axis, over a broadcast of the tails from any instance. -/
instance (priority := low) dimLeft {m : Nat} [rank : RankLE s₂ s₁]
    [tail : CommonBroadcast s₁ s₂ t] : CommonBroadcast (.dim m s₁) s₂ (.dim m t) :=
  ⟨by rw [broadcastShape?_dim_left rank.le, tail.eq]; rfl⟩

/-- A longer second operand keeps its outer axis, over a broadcast of the tails from any instance.
-/
instance (priority := low) dimRight {n : Nat} [rank : RankLE s₁ s₂]
    [tail : CommonBroadcast s₁ s₂ t] : CommonBroadcast s₁ (.dim n s₂) (.dim n t) :=
  ⟨by rw [broadcastShape?_comm, broadcastShape?_dim_left rank.le, broadcastShape?_comm, tail.eq]
      rfl⟩

/-- Outer axes of equal-rank operands combine their extents, over a broadcast of the tails from any
instance. -/
instance (priority := low) dimDim {m n k : Nat} [same : SameRank s₁ s₂]
    [extent : CommonExtent m n k] [tail : CommonBroadcast s₁ s₂ t] :
    CommonBroadcast (.dim m s₁) (.dim n s₂) (.dim k t) :=
  ⟨by rw [broadcastShape?_dim_dim same.rank_eq, tail.eq, extent.eq]; rfl⟩

/-- The common shape when the first operand has at least the second's rank. -/
instance ofLeading [leading : Leading s₁ s₂ t] : CommonBroadcast s₁ s₂ t := ⟨leading.eq⟩

/-- The common shape when the second operand has at least the first's rank. -/
instance ofLeading' [leading : Leading s₂ s₁ t] : CommonBroadcast s₁ s₂ t :=
  ⟨(broadcastShape?_comm s₁ s₂).trans leading.eq⟩

instance scalarLeft (s : Shape) : CommonBroadcast .scalar s s :=
  ofCanBroadcastTo (scalar_canBroadcastTo s)

instance scalarRight (s : Shape) : CommonBroadcast s .scalar s :=
  ofCanBroadcastTo' (scalar_canBroadcastTo s)

/-- Equal shapes are their own common shape. Declared last, so instance search tries it first. -/
instance self (s : Shape) : CommonBroadcast s s s := ⟨broadcastShape?_self s⟩

end CommonBroadcast

end TorchLean.Shape
