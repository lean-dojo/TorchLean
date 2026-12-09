/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Normalization

/-!
# Group normalization with channels on axis 1

`Tensor.groupNorm x dim groups gamma beta hGroups epsilon order` in
`TorchLean.Tensor.Layers.Normalization` takes its channel axis `dim` anywhere in the shape, and
normalizes the fibers over the last two axes of the view `[size before, groups, k, size after]`
of `x`, for `k = s.extent dim / groups` and the axes before and after `dim`, with
`Normalization.normalizedFibers`, the normalization of layer and batch normalization.

`groupNorm_one_apply` states it for inputs of shape `[batch, channels] ++ spatial`, the `(N, C, *)`
of `torch.nn.GroupNorm` (PyTorch 2.8 docs), whose group count divides the channels. Channel `j` of
group `g` is channel `g * k + j`, and the group `g` of batch item `b` is the slice of the `k`
channels from `g * k` on at every spatial position, a set of eq. (7) in Wu and He, "Group
Normalization" (2018, arXiv:1803.08494), read as the vector of its `k * size spatial` entries in
row-major order, channel by channel. An entry of the group is `normalizedEntry` of that vector
without recentering: the entry less the group's mean, divided by the scale of the centered group
and by the root of the mean of the squared scaled group plus the scaled `epsilon`, with the
fallback of `normalizedEntry` where that quotient and the group's scale are not finite, then scaled
by `gamma` and shifted by `beta` at its channel. `groupNorm_one_apply_of_isFinite` spells out the
statistics where the quotient is finite.
-/

@[expose] public section

open TorchLean.Tensor TorchLean.Shape
open FloatLib.Numerics (MathFunctions)
open Coord (linearize unlinearize unlinearize_linearize)
open TorchLean.Shape (rank size size_cons size_nil)

namespace TorchLean.GroupNorm
variable {α : Type} [Storage α] [Context α]

/-- Channel `j` of group `g`, `g * (channels / groups) + j`, is one of the `channels` channels. -/
theorem channel_lt {channels groups : Nat} (hGroups : groups ∣ channels) (g : Fin groups)
    (j : Fin (channels / groups)) : g.val * (channels / groups) + j.val < channels :=
  calc g.val * (channels / groups) + j.val < (g.val + 1) * (channels / groups) := by
        rw [Nat.succ_mul]
        exact Nat.add_lt_add_left j.isLt _
    _ ≤ groups * (channels / groups) := Nat.mul_le_mul_right _ g.isLt
    _ = channels := Nat.mul_div_cancel' hGroups

end TorchLean.GroupNorm

namespace TorchLean.Tensor
open TorchLean.GroupNorm
variable {α : Type} [Storage α] [Context α]

-- The proofs read the view `Shape.groupedView` as the list it is.
attribute [local semireducible] Shape.groupedView in
/-- The row-major index of a coordinate `c` of the view `[batch, groups, k, size spatial]` of
`[batch, channels] ++ spatial` is the index of its entry in its group plus the size
`k * size spatial` of a group times the index of its batch item and group. -/
private theorem linearize_groupedView_one {batch channels groups : Nat} {spatial : Shape}
    (c : (Shape.groupedView (batch :: channels :: spatial) ⟨1, by simp⟩ groups).Coord) :
    (linearize c).val =
      (linearize (listedCoord (Shape.groupAxes _ _ groups) c)).val +
        channels / groups * Shape.size spatial *
          (linearize (keptCoord (Shape.groupAxes _ _ groups) c)).val := by
  have h : (linearize c).val =
      (linearize (listedCoord (Shape.groupAxes _ _ groups) c)).val +
        Shape.size ((Shape.groupedView _ _ groups).selectAxes (Shape.groupAxes _ _ groups)) *
          (linearize (keptCoord (Shape.groupAxes _ _ groups) c)).val :=
    linearize_val_split (axis := 2) (by rw [Shape.rank_groupedView]; omega) c
  simp only [Shape.size_groupAxes] at h
  exact h

attribute [local semireducible] Shape.groupedView in
/-- With the channels on axis 1 of `[batch, channels] ++ spatial`, the entry of `Tensor.groupNorm`
at batch item `b`, channel `j` of group `g` (channel `g * k + j` for `k = channels / groups`) and
spatial position `r` is `normalizedEntry` without recentering of the group: the vector of the
`k * size spatial` entries `x (b, g * k + c.1, c.2)` at the coordinates `c` of `k :: spatial` in
row-major order, with `gamma` and `beta` at the channel. -/
theorem groupNorm_one_apply {batch channels groups : Nat} {spatial : Shape}
    (x : Tensor α (batch :: channels :: spatial)) (gamma beta : Tensor α [channels])
    (hGroups : groups ∣ channels) (epsilon : α) (order : ReduceOrder)
    (b : Fin batch) (g : Fin groups) (j : Fin (channels / groups)) (r : Shape.Coord spatial) :
    groupNorm x ⟨1, by simp⟩ groups gamma beta hGroups epsilon order
        (b, ⟨g * (channels / groups) + j, channel_lt hGroups g j⟩, r) =
      normalizedEntry (Shape.size (channels / groups :: spatial))
        (fun i => x (b, ⟨g * (channels / groups) + (unlinearize i).1,
          channel_lt hGroups g (unlinearize i).1⟩, (unlinearize i).2))
        (x (b, ⟨g * (channels / groups) + j, channel_lt hGroups g j⟩, r))
        (gamma.getScalar ⟨g * (channels / groups) + j, channel_lt hGroups g j⟩)
        (beta.getScalar ⟨g * (channels / groups) + j, channel_lt hGroups g j⟩) epsilon order
        false := by
  have hb : channels * Shape.size spatial * b.val =
      channels / groups * Shape.size spatial * (groups * b.val) := by
    conv_lhs => rw [(Nat.mul_div_cancel' hGroups).symm]
    ring
  have hj : (linearize r).val + Shape.size spatial * j.val <
      channels / groups * Shape.size spatial := by
    have := (linearize (s := channels / groups :: spatial) (j, r)).isLt
    rwa [Coord.linearize_cons_val, Shape.size_cons] at this
  have e0 : (linearize (s := []) ()).val = 0 := by
    have := (linearize (s := []) ()).isLt
    simp only [Shape.size, List.prod_nil] at this
    omega
  have hx (b : Fin batch) (ch : Fin channels) (q : Shape.Coord spatial) :
      (linearize (s := batch :: channels :: spatial) (b, ch, q)).val =
        (linearize q).val + Shape.size spatial * ch.val +
          channels * Shape.size spatial * b.val := by
    rw [Coord.linearize_cons_val (s := channels :: spatial),
      Coord.linearize_cons_val (s := spatial)]
    simp only [Shape.size_cons]
  let cv : (Shape.groupedView (batch :: channels :: spatial) ⟨1, by simp⟩ groups).Coord :=
    (⟨b, by simp [Shape.size]⟩, g, j, linearize r, ())
  have hcv : (linearize cv).val = (linearize r).val + Shape.size spatial * j.val +
      channels / groups * Shape.size spatial * (g.val + groups * b.val) := by
    show (linearize (s := [Shape.size [batch], groups, channels / groups, Shape.size spatial])
      (⟨b, _⟩, g, j, linearize r, ())).val = _
    rw [Coord.linearize_cons_val (s := [groups, channels / groups, Shape.size spatial]),
      Coord.linearize_cons_val (s := [channels / groups, Shape.size spatial]),
      Coord.linearize_cons_val (s := [Shape.size spatial]), Coord.linearize_cons_val (s := []), e0]
    simp only [Shape.size_cons, Shape.size_nil]
    ring
  have hentry : (linearize cv).val =
      (linearize (s := batch :: channels :: spatial)
        (b, ⟨g * (channels / groups) + j, channel_lt hGroups g j⟩, r)).val := by
    rw [hcv, hx]
    dsimp only
    rw [hb]
    ring
  -- The group of `cv` is `g + groups * b` in the row-major order of the view's first two axes.
  have hkept : (linearize (keptCoord (Shape.groupAxes _ _ groups) cv)).val =
      g.val + groups * b.val := by
    have hlt := (linearize (listedCoord (Shape.groupAxes _ _ groups) cv)).isLt
    simp only [Shape.size_groupAxes] at hlt
    have hpos := Nat.zero_lt_of_lt hj
    exact ((Nat.div_mod_unique hpos).2 ⟨(linearize_groupedView_one cv).symm, hlt⟩).1.symm.trans
      ((Nat.div_mod_unique hpos).2 ⟨hcv.symm, hj⟩).1
  unfold groupNorm
  rw [reshape_apply_of_val _ _ _ cv hentry.symm,
    Normalization.normalizedFibers_apply (n := Shape.size (channels / groups :: spatial)) _ _ _ _ _
      _ _ _ _ (Shape.size_groupAxes _ _ _)]
  congr 1
  · funext i
    refine reshape_apply_of_val _ _ _ _ ?_
    have hi := Coord.linearize_cons_val (s := spatial) (unlinearize i).1 (unlinearize i).2
    rw [Prod.mk.eta, Coord.linearize_unlinearize] at hi
    rw [linearize_groupedView_one, listedCoord_reduceSource, keptCoord_reduceSource,
      Coord.linearize_unlinearize, Fin.val_cast, hkept, hx]
    dsimp only
    rw [hi, hb]
    ring
  · exact reshape_apply_of_val _ _ _ _ hentry
  all_goals
    rw [broadcast_listedAxis_apply, getScalar_eq_apply]
    refine reshape_apply_of_val _ _ _ _ ?_
    show (linearize (s := [groups, channels / groups]) (g, j, ())).val =
      (linearize (s := [channels]) (⟨g * (channels / groups) + j, channel_lt hGroups g j⟩, ())).val
    rw [Coord.linearize_cons_val (s := [channels / groups]),
      Coord.linearize_cons_val (n := channels / groups) (s := []),
      Coord.linearize_cons_val (n := channels) (s := [])]
    simp only [e0, Shape.size_cons, Shape.size_nil]
    ring

/-- Where its quotient before `gamma` and `beta` is finite, the entry of `groupNorm_one_apply` is
its ordinary branch: the entry of `x` less the mean `mean` of the group, divided by `scale`, the
larger of the largest centered entry of the group and `sqrt |epsilon|` with its gradient stopped,
and by the root of the mean `meanSquare` of the squared scaled group plus
`epsilon / scale / scale`, then scaled by `gamma` and shifted by `beta` at its channel. The sums
add in `order`. -/
theorem groupNorm_one_apply_of_isFinite {batch channels groups : Nat} {spatial : Shape}
    (x : Tensor α (batch :: channels :: spatial)) (gamma beta : Tensor α [channels])
    (hGroups : groups ∣ channels) (epsilon : α) (order : ReduceOrder)
    (b : Fin batch) (g : Fin groups) (j : Fin (channels / groups)) (r : Shape.Coord spatial) :
    let n := Shape.size (channels / groups :: spatial)
    let channel : Fin channels := ⟨g * (channels / groups) + j, channel_lt hGroups g j⟩
    let group : Fin n → α := fun i => x (b, ⟨g * (channels / groups) + (unlinearize i).1,
      channel_lt hGroups g (unlinearize i).1⟩, (unlinearize i).2)
    let mean := Algebraic.divNat (order.fold n (· + ·) 0 group) n
    let largest := (List.finRange (n - 1)).foldl
      (fun acc (i : Fin (n - 1)) => Context.maximum acc
        (Algebraic.abs (group ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩ - mean)))
      (Algebraic.abs (group ⟨0, Nat.zero_lt_of_lt (linearize (s := channels / groups :: spatial)
        (j, r)).isLt⟩ - mean))
    let scale := Context.detach
      (Context.maximum largest (MathFunctions.sqrt (Max.max (Algebraic.abs epsilon) 0)))
    let meanSquare := Algebraic.divNat (order.fold n (· + ·) 0 fun i =>
      (group i - mean) / scale * ((group i - mean) / scale)) n
    let quotient := (x (b, channel, r) - mean) / scale /
      MathFunctions.sqrt (meanSquare + epsilon / scale / scale)
    Context.isFinite quotient = true →
      groupNorm x ⟨1, by simp⟩ groups gamma beta hGroups epsilon order (b, channel, r) =
        quotient * gamma.getScalar channel + beta.getScalar channel := by
  intro n channel group mean largest scale meanSquare quotient hfinite
  have hpos : 0 < Shape.size (channels / groups :: spatial) :=
    Nat.zero_lt_of_lt (linearize (s := channels / groups :: spatial) (j, r)).isLt
  refine (groupNorm_one_apply x gamma beta hGroups epsilon order b g j r).trans ?_
  unfold normalizedEntry
  simp only [hpos, ↓reduceDIte, Nat.pos_iff_ne_zero.mp hpos, ↓reduceIte, Bool.false_eq_true]
  exact congrArg (fun q => q * gamma.getScalar channel + beta.getScalar channel)
    (Context.orFinite_eq_self _ hfinite)

end TorchLean.Tensor
