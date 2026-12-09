/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Matmul.Tiled
public import TorchLean.CUDA.Kernel.Matmul.Staged

/-!
# Choosing and launching the reproducible product's kernel

A product runs the kernel of `Matmul.source`, one thread per output entry, the tiled kernel of
`Matmul.Tiled.source`, a tile of entries per thread, or the staged kernel of
`Matmul.Staged.source`, a `64 × 64` tile per block of 256 threads (`Matmul.Staged.lanes`) that copy
the operands' rows and columns into shared memory (`Variant`). All three compute `kernelEntry` at
every entry, for every arithmetic (`Matmul.source_denotes`, `Matmul.Tiled.source_denotes`,
`Matmul.Staged.source_denotes`), so on a device whose operations implement one fixed arithmetic,
the choice of kernel changes the running time of a product and not the bits of its result. NaN
payloads are the exception: IEEE 754 does not say which of several input NaNs an operation's result
carries, and on the same operands the CUDA tests find NaN entries whose payloads differ between
kernels.

`choose` picks the staged kernel when its tiling is representable, the output matrices have at
least 64 rows and columns, and the product has at least `2 ^ 18` entries or a right operand whose
columns are not contiguous.
Measured on an A100, binary32, `2048 × 2048 × 2048`: 1.62, 1.47, 1.38 and 1.42 ms with neither,
the left, the right and both operands transposed, against 3.08, 2.59, 9.10 and 10.8 ms for the
tiled kernel and 6.4 to 60 ms for one thread per entry; binary64 3.0, 2.5, 2.9 and 3.0 ms against
5.0, 5.8, 9.9 and 10.3 ms. Below `2 ^ 18` entries with contiguous columns the two are close, and
one thread per entry keeps them (`256 × 256 × 256`: 0.023 ms against 0.032 ms, though at
`128 × 128 × 128` the staged kernel takes 0.019 ms against 0.027 ms); with a transposed right
operand the staged kernel is quicker there too (0.031 ms against 0.19 ms). Products with fewer than
64 rows or columns keep the tiled kernel when they have many entries and the tile fits the shape and
the index arithmetic, with tiles measured before: `4 × 2` when the right operand's columns are
contiguous across neighbouring entries, `4 × 4` when the left operand's rows are too, and `8 × 2`
otherwise. Smaller products, and matrix-vector products, keep one thread per entry.

`Launch` is what the native code needs to run a generated kernel:

- its source text;
- the number of threads, at most the number of output entries: one per entry, one per tile for a
  tiled kernel, and a block's lanes per tile for the staged kernel;
- the threads per block, taken from the source (`Kernel.CUDA.Source.lanes`), which the staged
  kernel's guard requires;
- the launch contract of a fresh output: the number of output entries, which the threads store
  once each (the sources' certificates `Kernel.Thread.Program.Owns`,
  `Kernel.Block.Program.Owns`), and the input extents the kernel's guard checks (`need`).

The native code allocates the output uninitialized, so it checks both before it launches: a kernel
whose guard rejected the inputs would return without storing.
-/

@[expose] public section

namespace TorchLean.Kernel.Matmul

open TorchLean.Kernel

/-- Which generated kernel computes a product. -/
inductive Variant where
  /-- One thread per output entry (`Matmul.source`). -/
  | scalar
  /-- A tile of output entries per thread (`Matmul.Tiled.source`). -/
  | tiled (g : Tile)
  /-- A `64 × 64` tile of output entries per block of 256 threads (`Matmul.Staged.lanes`), whose
  operands are staged through shared memory (`Matmul.Staged.source`). -/
  | staged
  deriving Repr, DecidableEq

/-- The variant's part of the native code's cache key. Distinct variants have distinct keys, so the
same shape, dtype, start flag and key give the same kernel. -/
def Variant.key : Variant → String
  | .scalar => "scalar"
  | .tiled g => s!"tiled {g.rows} {g.cols}"
  | .staged => "staged"

/-- The kernel of a product of shape `s`: staged when its matrices have at least 64 rows and
columns, it has at least `2 ^ 18` entries or a right operand whose columns are not contiguous, and
its staged tiling is representable; else tiled when it has at least `2 ^ 18` entries and the tile
fits the shape and is representable; else one thread per entry. -/
def Variant.choose (s : Problem) : Variant :=
  let g : Tile :=
    if s.right.outer = 1 then if s.left.outer = 1 then ⟨4, 4⟩ else ⟨4, 2⟩ else ⟨8, 2⟩
  if 64 ≤ s.m ∧ 64 ≤ s.p ∧ (2 ^ 18 ≤ s.count ∨ s.right.outer ≠ 1) ∧ Staged.Representable s then
    .staged
  else if 2 ^ 18 ≤ s.count ∧ g.rows ≤ s.m ∧ g.cols ≤ s.p ∧ Tiled.Representable s g then .tiled g
  else .scalar

/-- A generated kernel and the threads to launch it with. The default, an empty source with no
thread, is the placeholder of a product that runs no generated kernel. -/
structure Launch where
  /-- The kernel's CUDA source. -/
  text : String
  /-- The number of threads, which the native code also passes as the kernel's logical count. -/
  threads : UInt64
  /-- The threads of a block, the source's `lanes`: the native code launches blocks of
  `lanes × 1 × 1` threads. -/
  lanes : UInt64
  /-- The output entries, which the threads store once each, so the native code allocates them
  uninitialized. -/
  count : UInt64
  /-- The scalars each input must hold, which the kernel's guard checks before its body and the
  native code before it launches. -/
  need : Array UInt64
  deriving Inhabited

/-- The kernel of `variant` for a product of shape `s` in a native format, continuing from input
2 when `start` is set, its thread count, its source's block width, its output entries and its
inputs' extents. -/
def launch (format : TorchLean.Kernel.CUDA.Format) (s : Problem) (start : Bool) :
    Variant → Except String Launch
  | .scalar => do
      let source ← Matmul.source format s start
      return { text := source.text, threads := s.count.toUInt64, lanes := source.lanes.toUInt64,
               count := s.count.toUInt64, need := s.need start }
  | .tiled g => do
      let source ← Tiled.source format s g start
      return { text := source.text, threads := (tiles s g).toUInt64,
               lanes := source.lanes.toUInt64, count := s.count.toUInt64, need := s.need start }
  | .staged => do
      let source ← Staged.source format s start
      return { text := source.text, threads := (Staged.workers s).toUInt64,
               lanes := source.lanes.toUInt64, count := s.count.toUInt64, need := s.need start }

/-- A launch is the scalar kernel with one thread per entry, the tiled kernel with one thread per
tile, or the staged kernel with a block's lanes per tile, each in blocks of its source's lanes, so
`Matmul.source_denotes`, `Matmul.Tiled.source_denotes` or `Matmul.Staged.source_denotes` gives its
text's meaning, and every launch carries the product's output entries and input extents. -/
theorem exists_source_of_launch_eq_ok {format : TorchLean.Kernel.CUDA.Format} {s : Problem}
    {start : Bool} {variant : Variant}
    {l : Launch} (h : launch format s start variant = .ok l) :
    l.count = s.count.toUInt64 ∧ l.need = s.need start ∧
    ((∃ source, variant = .scalar ∧ Matmul.source format s start = .ok source ∧
      l.text = source.text ∧ l.threads = s.count.toUInt64 ∧ l.lanes = source.lanes.toUInt64) ∨
    (∃ g source, variant = .tiled g ∧ Tiled.source format s g start = .ok source ∧
      l.text = source.text ∧ l.threads = (tiles s g).toUInt64 ∧
        l.lanes = source.lanes.toUInt64) ∨
    (∃ source, variant = .staged ∧ Staged.source format s start = .ok source ∧
      l.text = source.text ∧ l.threads = (Staged.workers s).toUInt64 ∧
        l.lanes = source.lanes.toUInt64)) := by
  cases variant with
  | scalar =>
      cases hs : Matmul.source format s start with
      | error e => simp [launch, hs, bind, Except.bind] at h
      | ok source =>
          simp only [launch, hs, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
          exact ⟨by rw [← h], by rw [← h],
            .inl ⟨source, rfl, rfl, by rw [← h], by rw [← h], by rw [← h]⟩⟩
  | tiled g =>
      cases hs : Tiled.source format s g start with
      | error e => simp [launch, hs, bind, Except.bind] at h
      | ok source =>
          simp only [launch, hs, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
          exact ⟨by rw [← h], by rw [← h],
            .inr (.inl ⟨g, source, rfl, hs, by rw [← h], by rw [← h], by rw [← h]⟩)⟩
  | staged =>
      cases hs : Staged.source format s start with
      | error e => simp [launch, hs, bind, Except.bind] at h
      | ok source =>
          simp only [launch, hs, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
          exact ⟨by rw [← h], by rw [← h],
            .inr (.inr ⟨source, rfl, rfl, by rw [← h], by rw [← h], by rw [← h]⟩)⟩

end TorchLean.Kernel.Matmul
