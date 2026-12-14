/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional

/-!
# Nearest-neighbour upsampling and pixel shuffle

`nn.functional.upsampleNearest` repeats every entry of the spatial axes of a channels-first tensor
`leading ++ (channels :: spatial)` by an integer factor per axis, at any spatial rank: PyTorch's
`torch.nn.functional.interpolate(x, scale_factor=s, mode="nearest")` and `nn.Upsample` with integer
factors, the upsampling of U-Net and diffusion decoders. It is a view with a unit axis after each
spatial axis, one `Op.broadcast` along those axes and a view back, so every interpreter computes it
with the operators it already has (the CUDA tape with one broadcast on the device), the value is
exact, and the pullback is the broadcast's: each input entry receives the sum of the cotangents of
its copies.

`nn.functional.pixelShuffle` moves `r × r` channel blocks of a 2-D channels-first tensor into the
spatial grid, PyTorch's `torch.nn.functional.pixel_shuffle(x, r)`: a view, two adjacent axis swaps
and a view back, exact in value and pullback.

Not here: interpolation that mixes entries (linear, bilinear, bicubic) and factors that are not
integers.
-/

@[expose] public section

namespace TorchLean
namespace nn.functional

open TorchLean.Tensor
open Ops

namespace Upsample

/-- The spatial axes `axes` (each an extent and a factor) with a unit axis after each extent. -/
def split (axes : List (Nat × Nat)) : Shape := axes.flatMap fun p => [p.1, 1]

/-- The spatial axes `axes` with each factor after its extent. -/
def spread (axes : List (Nat × Nat)) : Shape := axes.flatMap fun p => [p.1, p.2]

/-- The input extents of `axes`. -/
def input (axes : List (Nat × Nat)) : Shape := axes.map Prod.fst

/-- The output extents of `axes`: each extent times its factor. -/
def output (axes : List (Nat × Nat)) : Shape := axes.map fun p => p.1 * p.2

theorem size_split (axes : List (Nat × Nat)) :
    Shape.size (split axes) = Shape.size (input axes) := by
  induction axes with
  | nil => rfl
  | cons p rest ih =>
      simp only [split, input, List.flatMap_cons, List.map_cons, Shape.size_append,
        Shape.size_cons, Shape.size_nil] at ih ⊢
      rw [ih]
      ring

theorem size_spread (axes : List (Nat × Nat)) :
    Shape.size (spread axes) = Shape.size (output axes) := by
  induction axes with
  | nil => rfl
  | cons p rest ih =>
      simp only [spread, output, List.flatMap_cons, List.map_cons, Shape.size_append,
        Shape.size_cons, Shape.size_nil] at ih ⊢
      rw [ih]
      ring

/-- Two axes per pair: the rank of `axes.flatMap fun p => [f p, g p]` is twice the number of
pairs, for every `f` and `g` (`split` and `spread` are two instances). -/
theorem rank_pairs (f g : Nat × Nat → Nat) (axes : List (Nat × Nat)) :
    Shape.rank (axes.flatMap fun p => [f p, g p]) = 2 * axes.length := by
  induction axes with
  | nil => rfl
  | cons p rest ih =>
      simp only [List.flatMap_cons, List.length_cons] at ih ⊢
      simp only [Shape.rank, List.length_append, List.length_cons, List.length_nil] at ih ⊢
      omega

/-- `split axes` has two axes per pair. -/
theorem rank_split (axes : List (Nat × Nat)) : (split axes).rank = 2 * axes.length :=
  rank_pairs _ _ axes

/-- `spread axes` has two axes per pair. -/
theorem rank_spread (axes : List (Nat × Nat)) : (spread axes).rank = 2 * axes.length :=
  rank_pairs _ _ axes

/-- Each unit axis of `split` broadcasts to its factor, behind a leading axis of extent `n`. -/
theorem canBroadcastTo (n : Nat) (axes : List (Nat × Nat)) :
    Shape.CanBroadcastTo (n :: split axes) (n :: spread axes) := by
  have core : ∀ axes : List (Nat × Nat), Shape.CanBroadcastTo (split axes) (spread axes) := by
    intro axes
    induction axes with
    | nil => exact Shape.CanBroadcastTo.scalar
    | cons p rest ih =>
        have hr : (split rest).rank = (spread rest).rank := by rw [rank_split, rank_spread]
        show Shape.CanBroadcastTo (p.1 :: 1 :: split rest) (p.1 :: p.2 :: spread rest)
        rw [Shape.canBroadcastTo_dim_dim_of_rank_eq (by simp [hr])]
        exact ⟨.inl rfl, (Shape.canBroadcastTo_dim_dim_of_rank_eq hr).mpr ⟨.inr rfl, ih⟩⟩
  rw [Shape.canBroadcastTo_dim_dim_of_rank_eq (by rw [rank_split, rank_spread])]
  exact ⟨.inl rfl, core axes⟩

end Upsample

/-- Nearest-neighbour upsampling of the spatial axes of `x : leading ++ (channels :: spatial)` by
an integer factor per axis, `axes` holding each spatial extent with its factor: along each spatial
axis, output entry `o` is input entry `o / factor`. PyTorch analogue:
`torch.nn.functional.interpolate(x, scale_factor=factors, mode="nearest")` with integer factors,
`nn.Upsample(scale_factor=..., mode="nearest")`. One broadcast between two views: exact, and its
pullback sums the cotangents of each entry's copies. -/
def upsampleNearest {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leading : Shape} {channels : Nat} (axes : List (Nat × Nat))
    (x : Ref (m := m) (α := α) (leading ++ channels :: Upsample.input axes)) :
    m (Ref (m := m) (α := α) (leading ++ channels :: Upsample.output axes)) := do
  let n := Shape.size leading * channels
  let split ← Ops.apply (m := m) (α := α)
    (.reshape (s := leading ++ channels :: Upsample.input axes) (t := n :: Upsample.split axes)
      (by simp [n, Upsample.size_split, Nat.mul_assoc])) (x, ())
  let spread ← Ops.apply (m := m) (α := α)
    (.broadcast (s := n :: Upsample.split axes) (t := n :: Upsample.spread axes)
      (Upsample.canBroadcastTo n axes).dims (Upsample.canBroadcastTo n axes).broadcastDims)
    (split, ())
  Ops.apply (m := m) (α := α)
    (.reshape (s := n :: Upsample.spread axes) (t := leading ++ channels :: Upsample.output axes)
      (by simp [n, Upsample.size_spread, Nat.mul_assoc])) (spread, ())

/-- Pixel shuffle with factor `r` of `x : leading ++ [channels * (r * r), height, width]`: output
entry `(c, h * r + i, w * r + j)` is input entry `(c * r * r + i * r + j, h, w)`. PyTorch analogue:
`torch.nn.functional.pixel_shuffle(x, r)`, the sub-pixel upsampling of super-resolution networks.
A view as `[N, channels, r, r, height, width]`, the axis swaps that give
`[N, channels, height, r, width, r]`, and a view back: exact in value and pullback. -/
def pixelShuffle {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leading : Shape} {channels height width : Nat} (r : Nat)
    (x : Ref (m := m) (α := α) (leading ++ [channels * (r * r), height, width])) :
    m (Ref (m := m) (α := α) (leading ++ [channels, height * r, width * r])) := do
  let n := Shape.size leading
  let blocks : Shape := [n, channels, r, r, height, width]
  let viewed ← Ops.apply (m := m) (α := α)
    (.reshape (s := leading ++ [channels * (r * r), height, width]) (t := blocks)
      (by simp [blocks, n, Nat.mul_assoc])) (x, ())
  -- `[n, c, r, r, h, w]` to `[n, c, r, h, r, w]` (depth 3), then to `[n, c, h, r, r, w]`
  -- (depth 2) and `[n, c, h, r, w, r]` (depth 4).
  let swap := fun (s : Shape) (depth : Nat) (v : Ref (m := m) (α := α) s) =>
    Ops.apply (m := m) (α := α)
      (.permute (s := s) (Shape.adjacentSwap s depth) (Shape.swapAdjacentAtDepth s depth)
        (Shape.permute_adjacentSwap s depth).symm) (v, ())
  let moved ← swap _ 3 viewed
  let moved ← swap _ 2 moved
  let moved ← swap _ 4 moved
  Ops.apply (m := m) (α := α)
    (.reshape (s := [n, channels, height, r, width, r]) (t := leading ++ [channels, height * r,
      width * r]) (by simp [n, Nat.mul_assoc])) (moved, ())

end nn.functional
end TorchLean
