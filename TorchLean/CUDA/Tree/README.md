# `TorchLean/CUDA/Tree`

We evaluate recursive functions over trees one level at a time. Nodes at the same level can run in
parallel on the host or on a GPU through LibTorch. The declarations are in the namespace
`TorchLean.Tree`, and the kernel expressions, readers and errors they use are in
`TorchLean.Kernel`.

## An example

With `TorchLean.Tree` open, `deriving Sig.Inductive` gives `BTree` its signature `BTree.sig`, and
`Fold.of` turns a structurally recursive function into a fold whose certificate Lean's kernel
checks:

```lean
import TorchLean.CUDA.Tree.Elab
import TorchLean.CUDA.Tree.Run
open TorchLean.Tree TorchLean.Kernel

inductive BTree where
  | leaf
  | node (l : BTree) (x : Float) (r : BTree)
  deriving Sig.Inductive

def BTree.sum : BTree → Float
  | .leaf => 0
  | .node l x r => l.sum + x + r.sum

def sumFold := Fold.of BTree.sum

def BTree.arena (t : BTree) : Arena Float :=
  Arena.encode (σ := BTree.sig) (T := fun _ => BTree) (s := 0) t

def small : BTree := .node (.node .leaf 1 .leaf) 2 (.node .leaf 3 .leaf)

#eval sumFold.eval (Reader.ofArrays #[]) small.arena  -- Except.ok 6.000000

theorem sumFold_eval (t : BTree)
    (h : Sig.Inductive.count (σ := BTree.sig) (T := fun _ => BTree) (s := 0) t < UInt64.size) :
    sumFold.eval (Reader.ofArrays #[]) t.arena = .ok t.sum :=
  sumFold.eval_encode _ t h

def sumOnGpu : IO (Array (Except Error Float)) := do
  sumFold.run (← Arena.upload BTree.sig small.arena) #[]
```

`sumFold_eval` holds for every tree with fewer than `2 ^ 64` nodes.

## Building and using it

`scripts/lake.sh build TorchLean.CUDA` builds the modules, and `scripts/lake.sh -Kcuda=true build`
(or `-Krocm=true` against a ROCm torch) links the device runs. In builds without LibTorch, uploads
fail with an `IO` error.

`Fold.of` accepts functions of the forms `T → α`, `T → Except Error α` and
`Reader α → T → Except Error α`, for a type `T` of one sort whose scalars are `Float`, `Float32`
or a configured binary format. It rejects a function it cannot compile with a message that names
the term. Folds over types with list fields and over mutual blocks are written by hand with
`Fold.select` and `Fold.eval_select_eq_reference`, as in `TorchLeanExamples/Tree/Folds.lean`.

`Fold.run` folds an arena in device memory, and falls back to the host on the downloaded arena
when a read fails on the device. `Hylo.run` and `Unfold.run` use the device when LibTorch and a
device are present, and the host otherwise. Each takes a `Scalar` instance whose arithmetic is
that of the fold, hylomorphism or unfold (the premise `native`, proved by `rfl` for the folds of
`Fold.of`). `Unfold.buildDevice` leaves the arena it builds in device memory, where `Fold.run`
can fold it. Tables of correctly rounded functions inside kernels are described in
[docs/KERNEL.md](../../../docs/KERNEL.md#tables).

- `Sig.lean`: signatures of inductive families, whose fields are scalars, `UInt64` indices,
  children and lists of children, and the class `Sig.Inductive`.
- `Derive.lean`: the deriving handler of `Sig.Inductive`, for one type or a mutual block.
- `Arena.lean`: leveled arenas, in which level `r + 1` holds the children of the rows of level
  `r`, with `Arena.encode`, `Arena.decode` and `Arena.decode_encode`.
- `Device.lean`: arenas in device memory, with `Arena.upload` and `Tree.DeviceArena.download`.
- `Fold.lean`: folds, which compute the levels from the deepest up, with the per-layer certificate
  `Fold.eval_eq_reference` and `Fold.eval_encode`.
- `Elab.lean`: `Fold.of`, which builds a fold and its certificate from a Lean function.
- `Row.lean`: row kernels, the CUDA source that computes one expression for every row.
- `Run.lean`: device runs of folds, `Step.runDevice` and `Fold.run`.
- `Expand.lean`: expansions of calls, one level per depth, placed by prefix sums.
- `Hylo.lean`: hylomorphisms, recursive functions whose calls need not follow the structure of a
  value.
- `Unfold.lean`: unfolds, which build the arena of a tree from seeds, also in device memory.

## What is proved

- `Arena.decode_encode`: every value with fewer than `2 ^ 64` nodes decodes from its arena, and
  `Arena.decode_ofBlocks_encode` states the same through the byte blocks of the device.
- `Fold.eval_encode` and `Step.schedule_eq`: the level schedule of a fold computes its Lean
  function, read failures included, in the arithmetic of its step, which may be any
  `Kernel.Arithmetic`. The same holds for the theorems below.
- `Row.denotes_emit` and `Step.denotes_source`: the CUDA text of a row kernel computes its
  expression for the native formats.
- `Hylo.results_eq` and `Unfold.results_eq` for every capacity, `Unfold.build_eq` for the arena
  that an unfold builds, and `Unfold.results_fold` for a fold over it. These certificates give
  partial correctness: they do not show that an expansion terminates, and a run past its capacity
  computes on the host.

## What is trusted

The device run is trusted: the runtime compiler (NVRTC, or hipRTC in a ROCm build), the launches
in `csrc/libtorch/tree.cpp` and their contract, the bytes transferred, and that the device
computes the arithmetic of the format, `ScalarFormat.arithmetic`. The class `Scalar` relates that
arithmetic to the arithmetic of the run, `Scalar.arithmetic` (`Scalar.isHom_arithmetic`). The CUDA
text for the configured binary formats (`Row.emitBinary`) is tested, not proved.

## Tests and benchmarks

`scripts/lake.sh -Kcuda=true exe tree_tests` runs the device checks of `TorchLeanTest/Tree` when a
device is available. With `TORCHLEAN_REQUIRE_CUDA=1` a missing device is an error.
`scripts/lake.sh exe torchlean tree_bench [--log2 K,...] [--device auto|cpu|cuda]` times the
stages of an arena and the folds, hylomorphisms, unfolds and tables of `TorchLeanExamples/Tree`,
on the host by default.
