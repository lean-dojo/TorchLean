/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Window

/-!
# Pooling past untouched leading axes

A pool whose window is the unit window along each axis of a leading shape (`Shape.Window.leading`)
pools each slice at every index of the leading shape through `mapLeading`
(`TorchLean.Tensor.pool_concat`, with the shape equation `Shape.pool_concat` and the step
`pool_cons` for one outermost axis, `Shape.Window.cons`). An axis with the unit window has a
one-cell window, so the windows, their row-major order, the sums, the divisors and the selections,
ties and NaNs included, are those of the slices.
-/

@[expose] public section

open TorchLean.Tensor TorchLean.Shape
open TorchLean.Shape (rank rank_cons rank_eq_length)

namespace TorchLean.Shape

/-! ## Pooled shapes with untouched leading axes -/

section PoolLeading

/-- A one-cell window with unit stride and dilation and no padding keeps the extent of an axis. -/
theorem poolExtent_one (n : Nat) (ceilMode : Bool) : poolExtent n 1 1 0 0 1 ceilMode = n := by
  unfold poolExtent
  by_cases hn : n = 0
  · simp [hn]
  · cases ceilMode <;> simp [hn, windowCount, dilatedKernelExtent] <;>
      (try split_ifs) <;> omega

variable {n : Nat} {s : Shape} (window : Window s.rank)

/-- Along axis zero, `window.cons` is the unit window. -/
theorem Window.cons_of_val_eq_zero {a : Fin (Shape.rank (n :: s))} (ha : a.val = 0) :
    window.cons.kernel a = 1 ∧ window.cons.stride a = 1 ∧ window.cons.padLow a = 0 ∧
      window.cons.padHigh a = 0 ∧ window.cons.dilation a = 1 := by
  obtain ⟨v, hv⟩ := a
  simp only at ha
  subst ha
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- Along axis `a + 1`, `window.cons` is `window` along axis `a`. -/
theorem Window.cons_of_val_eq_succ {a' : Fin (Shape.rank (n :: s))} {a : Fin s.rank}
    (ha : a'.val = a.val + 1) :
    window.cons.kernel a' = window.kernel a ∧ window.cons.stride a' = window.stride a ∧
      window.cons.padLow a' = window.padLow a ∧ window.cons.padHigh a' = window.padHigh a ∧
      window.cons.dilation a' = window.dilation a := by
  obtain ⟨v, hv⟩ := a'
  simp only at ha
  subst ha
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- Axis `a + 1` of `n :: s` has the extent of axis `a` of `s`. -/
theorem extent_cons_of_val_eq_succ {a' : Fin (Shape.rank (n :: s))} {a : Fin s.rank}
    (ha : a'.val = a.val + 1) : extent (n :: s) a' = extent s a := by
  obtain ⟨v, hv⟩ := a'
  simp only at ha
  subst ha
  rfl

/-- Pooling with `window.cons` keeps the outermost axis. -/
theorem pool_cons (ceilMode : Bool) :
    Shape.pool (n :: s) window.cons ceilMode = n :: s.pool window ceilMode := by
  obtain ⟨hk, hs, hl, hh, hd⟩ :=
    window.cons_of_val_eq_zero (n := n) (a := (0 : Fin (s.rank + 1))) rfl
  unfold Shape.pool
  erw [List.ofFn_succ (n := s.rank)]
  simp only [hk, hs, hl, hh, hd, poolExtent_one]
  rfl

/-- The window of a pool with `window.cons` has one cell along the outermost axis. -/
theorem poolWindow_cons : poolWindow (n :: s) window.cons = 1 :: s.poolWindow window := by
  unfold poolWindow
  erw [List.ofFn_succ (n := s.rank)]
  exact congrArg₂ List.cons
    (window.cons_of_val_eq_zero (n := n) (a := (0 : Fin (s.rank + 1))) rfl).1 rfl

section PoolPositionCons

variable {ceilMode : Bool} {O : (Shape.pool (n :: s) window.cons ceilMode).Coord}
  {K : (Shape.poolWindow (n :: s) window.cons).Coord} {o : (s.pool window ceilMode).Coord}
  {k : (s.poolWindow window).Coord}

/-- Along the outermost axis, which is not pooled, a window cell of an output coordinate sits at
the output's own index. -/
theorem poolPosition_cons_zero (hK₀ : Coord.index K 0 = 0) {a : Fin (Shape.rank (n :: s))}
    (ha : a.val = 0) : poolPosition window.cons ceilMode O K a = Coord.index O 0 := by
  obtain ⟨-, hs, -, -, hd⟩ := window.cons_of_val_eq_zero ha
  unfold poolPosition
  rw [hs, hd, ha, hK₀]
  simp

/-- Along an axis after the outermost one, a window cell sits where the cell with the same inner
indices sits in the pool of a slice. -/
theorem poolPosition_cons_succ (hO : ∀ b, Coord.index O (b + 1) = Coord.index o b)
    (hK : ∀ b, Coord.index K (b + 1) = Coord.index k b) {a' : Fin (Shape.rank (n :: s))}
    {a : Fin s.rank} (ha : a'.val = a.val + 1) :
    poolPosition window.cons ceilMode O K a' = poolPosition window ceilMode o k a := by
  obtain ⟨-, hs, -, -, hd⟩ := window.cons_of_val_eq_succ ha
  unfold poolPosition
  rw [hs, hd, ha, hO, hK]

end PoolPositionCons

/-- Pooling with `window` behind the unit window along each axis of a leading shape `L` keeps
`L`. -/
theorem pool_concat (L : Shape) {S : Shape} (window : Window S.rank) (ceilMode : Bool) :
    (L ++ S).pool (Window.leading L window) ceilMode = L ++ S.pool window ceilMode := by
  induction L with
  | scalar => rfl
  | dim m L ih =>
      show Shape.pool (m :: (L ++ S)) (Window.leading L window).cons ceilMode = _
      rw [pool_cons, ih]
      rfl

end PoolLeading

end TorchLean.Shape

namespace TorchLean

/-! ## Pooled tensors with untouched leading axes -/

section PoolLeading

variable {α : Type} [Storage α] [Context α]

/-- The row-major coordinate of a shape with an outermost axis of one: index zero there and the
same flat index into the rest. -/
theorem Shape.Coord.unlinearize_one_cons {w : Shape} (j : Fin (Shape.size (1 :: w))) :
    Coord.unlinearize j =
      ((0 : Fin 1), Coord.unlinearize (Fin.cast (Nat.one_mul _) j)) := by
  apply Coord.linearize_injective
  rw [Coord.linearize_unlinearize, Coord.linearize_cons]
  apply Fin.ext
  simp [finProdFinEquiv_apply_val]
  rfl

/-- `List.finRange m` is `List.finRange k` cast along `k = m`. -/
private theorem Tensor.finRange_eq_map_cast {m k : Nat} (h : k = m) :
    List.finRange m = (List.finRange k).map (Fin.cast h) := by
  subst h
  simp

/-- The coordinate of a shape `1 :: w` at a flat index of `w` is index zero followed by the
coordinate of `w` there. -/
theorem Shape.Coord.unlinearize_cast_one_cons {w w' : Shape} (hw : w' = 1 :: w)
    (h : Shape.size w = Shape.size w') (j : Fin (Shape.size w)) :
    Coord.unlinearize (s := w') (Fin.cast h j) =
      cast (congrArg Shape.Coord hw.symm) ((0 : Fin 1), Coord.unlinearize j) := by
  subst hw
  rw [unlinearize_one_cons]
  rfl

section PoolCons

variable {n : Nat} {s : Shape} {window : Shape.Window s.rank} {ceilMode : Bool}

/-- Let `O` be an output coordinate of the pool with `window.cons` and `K` a cell of its window
with index zero on the outermost axis. `K` reads the input at the outermost index of `O` followed
by the coordinate that the matching cell `k` of the matching output `o` of a slice reads. Where
that cell reads padding, so does `K`. -/
theorem Tensor.poolSource_cons {O : (Shape.pool (n :: s) window.cons ceilMode).Coord}
    {K : (Shape.poolWindow (n :: s) window.cons).Coord} {i : Fin n}
    {o : (s.pool window ceilMode).Coord} {k : (s.poolWindow window).Coord}
    (hO₀ : Shape.Coord.index O 0 = i.val)
    (hO : ∀ b, Shape.Coord.index O (b + 1) = Shape.Coord.index o b)
    (hK₀ : Shape.Coord.index K 0 = 0)
    (hK : ∀ b, Shape.Coord.index K (b + 1) = Shape.Coord.index k b) :
    poolSource O K = (poolSource o k).map (Prod.mk i) := by
  have hl₀ := (window.cons_of_val_eq_zero (n := n) (a := (0 : Fin (s.rank + 1))) rfl).2.2.1
  have hl := fun b : Fin s.rank =>
    (window.cons_of_val_eq_succ (n := n) (a' := b.succ) (a := b) rfl).2.2.1
  have hiff : (∀ a, window.cons.padLow a ≤ Shape.poolPosition window.cons ceilMode O K a ∧
      Shape.poolPosition window.cons ceilMode O K a - window.cons.padLow a <
        Shape.extent (n :: s) a) ↔
      ∀ b, window.padLow b ≤ Shape.poolPosition window ceilMode o k b ∧
        Shape.poolPosition window ceilMode o k b - window.padLow b < s.extent b := by
    have hp₀ := Shape.poolPosition_cons_zero window hK₀ (O := O) (a := (0 : Fin (s.rank + 1))) rfl
    have hp := fun b : Fin s.rank => Shape.poolPosition_cons_succ window hO hK
      (a' := b.succ) (a := b) rfl
    have he := fun b : Fin s.rank => Shape.extent_cons_of_val_eq_succ (n := n)
      (a' := b.succ) (a := b) rfl
    have he₀ : Shape.extent (n :: s) (0 : Fin (s.rank + 1)) = n := rfl
    erw [Fin.forall_fin_succ (n := s.rank)]
    simp only [hl₀, hl, hp₀, hp, he₀, he, hO₀]
    simp
  unfold poolSource
  split_ifs with h₁ h₂ h₂
  · simp only [Option.map_some, Option.some.injEq]
    apply Shape.Coord.ext_index
    intro m hm
    cases m with
    | zero =>
        rw [Shape.Coord.index_ofFun, dite_eq_left hm, Shape.Coord.index_zero]
        dsimp only
        rw [Shape.poolPosition_cons_zero window hK₀ rfl,
          (window.cons_of_val_eq_zero (a := ⟨0, hm⟩) rfl).2.2.1, hO₀, Nat.sub_zero]
    | succ b =>
        have hb : b < s.rank := by simpa using hm
        rw [Shape.Coord.index_ofFun, dite_eq_left hm, Shape.Coord.index_cons_succ,
          Shape.Coord.index_ofFun, dite_eq_left hb]
        dsimp only
        rw [Shape.poolPosition_cons_succ window hO hK (a := ⟨b, hb⟩) rfl,
          (window.cons_of_val_eq_succ (a := ⟨b, hb⟩) rfl).2.2.1]
  · exact absurd (hiff.1 h₁) h₂
  · exact absurd (hiff.2 h₂) h₁
  · rfl

variable (window) in
/-- The window of `window.cons` has as many cells as the window of a slice. -/
theorem Shape.size_poolWindow_cons :
    Shape.size (s.poolWindow window) = Shape.size (Shape.poolWindow (n :: s) window.cons) := by
  rw [Shape.poolWindow_cons window, Shape.size_cons, Nat.one_mul]

variable (window) in
/-- The window cell of `window.cons` at a flat index is index zero on the outermost axis followed
by the window cell of a slice at that index. -/
theorem Shape.Coord.unlinearize_poolWindow_cons (j : Fin (Shape.size (s.poolWindow window))) :
    Coord.unlinearize (Fin.cast (size_poolWindow_cons (n := n) window) j) =
      cast (congrArg Shape.Coord (Shape.poolWindow_cons (n := n) window).symm)
        ((0 : Fin 1), Coord.unlinearize j) :=
  unlinearize_cast_one_cons (Shape.poolWindow_cons window) _ j

variable (x : Tensor α (n :: s)) {O : (Shape.pool (n :: s) window.cons ceilMode).Coord} {i : Fin n}
  {o : (s.pool window ceilMode).Coord}

/-- A window cell reads the input where the matching cell of the slice at the outermost index reads
the slice. -/
theorem Tensor.poolInput_cons (hO₀ : Shape.Coord.index O 0 = i.val)
    (hO : ∀ b, Shape.Coord.index O (b + 1) = Shape.Coord.index o b)
    (k : (s.poolWindow window).Coord) :
    poolInput x O (cast (congrArg Shape.Coord (Shape.poolWindow_cons (n := n) window).symm)
        ((0 : Fin 1), k)) = poolInput (unstack x i) o k := by
  have hsrc : poolSource O (cast (congrArg Shape.Coord
      (Shape.poolWindow_cons (n := n) window).symm) ((0 : Fin 1), k)) =
        (poolSource o k).map (Prod.mk i) :=
    poolSource_cons hO₀ hO
      (Shape.Coord.index_cast (Shape.poolWindow_cons window).symm ((0 : Fin 1), k) 0) fun b =>
      (Shape.Coord.index_cast (Shape.poolWindow_cons window).symm ((0 : Fin 1), k) (b + 1)).trans
        rfl
  unfold poolInput
  rw [hsrc]
  cases poolSource o k with
  | none => rfl
  | some c => exact (Tensor.unstack_apply x i c).symm

/-- At an output coordinate, the window sum is the window sum of the matching coordinate of the
slice at its outermost index, taken in the same order. -/
theorem Tensor.poolSum_cons (hO₀ : Shape.Coord.index O 0 = i.val)
    (hO : ∀ b, Shape.Coord.index O (b + 1) = Shape.Coord.index o b) :
    poolSum x O = poolSum (unstack x i) o := by
  simp only [poolSum, windowSum]
  rw [finRange_eq_map_cast (Shape.size_poolWindow_cons (n := n) window), List.foldl_map]
  simp only [Coord.unlinearize_poolWindow_cons (n := n) window, poolInput_cons x hO₀ hO]

/-- An average divides by the cell count of the matching coordinate of the slice. -/
theorem Tensor.poolCount_cons (countIncludePad : Bool) (hO₀ : Shape.Coord.index O 0 = i.val)
    (hO : ∀ b, Shape.Coord.index O (b + 1) = Shape.Coord.index o b) :
    poolCount countIncludePad O = poolCount countIncludePad o := by
  unfold poolCount
  rw [finRange_eq_map_cast (Shape.size_poolWindow_cons (n := n) window), List.countP_map]
  congr 1
  funext j
  simp only [Function.comp_apply, Coord.unlinearize_poolWindow_cons (n := n) window]
  have hK₀ := Shape.Coord.index_cast (Shape.poolWindow_cons (n := n) window).symm
    ((0 : Fin 1), Coord.unlinearize j) 0
  have hK := fun b => (Shape.Coord.index_cast (Shape.poolWindow_cons (n := n) window).symm
    ((0 : Fin 1), Coord.unlinearize j) (b + 1)).trans rfl
  cases countIncludePad with
  | false =>
      simp only [Bool.false_eq_true, ite_false]
      rw [poolSource_cons hO₀ hO hK₀ hK, Option.isSome_map]
  | true =>
      simp only [ite_true, decide_eq_decide]
      obtain ⟨-, -, hl₀, hh₀, -⟩ :=
        window.cons_of_val_eq_zero (n := n) (a := (0 : Fin (s.rank + 1))) rfl
      have hl := fun b : Fin s.rank =>
        (window.cons_of_val_eq_succ (n := n) (a' := b.succ) (a := b) rfl).2.2.1
      have hh := fun b : Fin s.rank =>
        (window.cons_of_val_eq_succ (n := n) (a' := b.succ) (a := b) rfl).2.2.2.1
      have hp₀ := Shape.poolPosition_cons_zero window hK₀ (O := O)
        (a := (0 : Fin (s.rank + 1))) rfl
      have hp := fun b : Fin s.rank => Shape.poolPosition_cons_succ window hO hK
        (a' := b.succ) (a := b) rfl
      have he := fun b : Fin s.rank => Shape.extent_cons_of_val_eq_succ (n := n)
        (a' := b.succ) (a := b) rfl
      have he₀ : Shape.extent (n :: s) (0 : Fin (s.rank + 1)) = n := rfl
      erw [Fin.forall_fin_succ (n := s.rank)]
      simp only [hl₀, hh₀, hl, hh, hp₀, hp, he₀, he, hO₀, Nat.add_zero, i.isLt, true_and]

/-- At an output coordinate, a maximum or minimum pool selects the coordinate that the slice at its
outermost index selects at the matching output, behind that index. Both run the same scan in the
same order, so they make the same choice at ties and NaNs. -/
theorem Tensor.poolIndices_cons (largest : Bool) (hO₀ : Shape.Coord.index O 0 = i.val)
    (hO : ∀ b, Shape.Coord.index O (b + 1) = Shape.Coord.index o b) :
    poolIndices largest x window.cons ceilMode O =
      (poolIndices largest (unstack x i) window ceilMode o).map (Prod.mk i) := by
  unfold poolIndices poolSelect
  rw [Tensor.get_ofCoordFn, Tensor.get_ofCoordFn,
    finRange_eq_map_cast (Shape.size_poolWindow_cons (n := n) window), List.foldl_map]
  simp only [Coord.unlinearize_poolWindow_cons (n := n) window]
  refine List.foldl_hom (Option.map (Prod.mk i)) (init := none) fun best j => ?_
  have hK₀ := Shape.Coord.index_cast (Shape.poolWindow_cons (n := n) window).symm
    ((0 : Fin 1), Coord.unlinearize j) 0
  have hK := fun b => (Shape.Coord.index_cast (Shape.poolWindow_cons (n := n) window).symm
    ((0 : Fin 1), Coord.unlinearize j) (b + 1)).trans rfl
  rw [poolSource_cons hO₀ hO hK₀ hK]
  cases poolSource o (Coord.unlinearize j) with
  | none => rfl
  | some c =>
      cases best with
      | none => rfl
      | some b =>
          simp only [Option.map_some, Tensor.unstack_apply]
          split_ifs <;> rfl

/-- Pooling with `window.cons`, the unit window on the outermost axis, pools each slice along that
axis: the same windows in the same order, so the same sums, divisors and selections. -/
theorem Tensor.pool_cons (op : PoolOp) :
    pool op x window.cons ceilMode =
      castShape (stackLeading fun i => pool op (unstack x i) window ceilMode)
        (Shape.pool_cons window ceilMode).symm := by
  apply Tensor.ext
  intro O
  rw [castShape_apply]
  obtain ⟨i, o, hc⟩ : ∃ i o, cast (congrArg Shape.Coord
      (Shape.pool_cons (n := n) window ceilMode).symm.symm) O = (i, o) :=
    ⟨_, _, rfl⟩
  have hO₀ : Shape.Coord.index O 0 = i.val := by
    rw [← Shape.Coord.index_cast (Shape.pool_cons window ceilMode) O 0, hc]
    rfl
  have hO : ∀ b, Shape.Coord.index O (b + 1) = Shape.Coord.index o b := by
    intro b
    rw [← Shape.Coord.index_cast (Shape.pool_cons window ceilMode) O (b + 1), hc]
    rfl
  rw [hc, Tensor.stackLeading_apply]
  cases op with
  | sum =>
      rw [pool_sum_apply, pool_sum_apply]
      exact poolSum_cons x hO₀ hO
  | avg countIncludePad =>
      rw [pool_avg_apply, pool_avg_apply]
      exact congrArg₂ Algebraic.divNat (poolSum_cons x hO₀ hO)
        (poolCount_cons countIncludePad hO₀ hO)
  | max =>
      rw [pool_max_apply, pool_max_apply, poolIndices_cons x true hO₀ hO]
      cases poolIndices true (unstack x i) window ceilMode o with
      | none => rfl
      | some c => exact (Tensor.unstack_apply x i c).symm
  | min =>
      rw [pool_min_apply, pool_min_apply, poolIndices_cons x false hO₀ hO]
      cases poolIndices false (unstack x i) window ceilMode o with
      | none => rfl
      | some c => exact (Tensor.unstack_apply x i c).symm

/-- Pooling with `window` behind the unit window along each axis of a leading shape `L` pools each
slice at every index of `L` (`mapLeading`). Each slice keeps its windows and their order, so the
sums, divisors and selections agree, ties and NaNs included. -/
theorem Tensor.pool_concat (op : PoolOp) (L : Shape) {S : Shape} (window : Shape.Window S.rank)
    (x : Tensor α (L ++ S)) (ceilMode : Bool) :
    pool op x (Shape.Window.leading L window) ceilMode =
      castShape (mapLeading L (fun t : Tensor α S => pool op t window ceilMode) x)
        (Shape.pool_concat L window ceilMode).symm := by
  induction L with
  | scalar => rfl
  | dim m L ih =>
      have key : ∀ {A B : Shape} (h : A = B) (g : Fin m → Tensor α A),
          stackLeading (fun i => castShape (g i) h) =
              castShape (stackLeading g) (congrArg (m :: ·) h) := by
        intro A B h g
        subst h
        rfl
      show pool op x (Shape.Window.leading L window).cons ceilMode = _
      rw [pool_cons x op]
      simp only [ih, key, castShape_trans]
      rfl

end PoolCons

end PoolLeading

end TorchLean
