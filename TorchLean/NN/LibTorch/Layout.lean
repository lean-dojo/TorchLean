/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.OpKernel

/-!
# CUDA entries of strided slices, padding, concatenation, replacing scatters and cumulative sums

Data movements and a scan of any rank composed from native calls that already exist. Three data
movements, each a copy of words that keeps every value's bits, are built on two native calls:
`Buffer.stridedSlice` reads the entries of a buffer at `start + step * i` along every axis, and
`Buffer.stridedEmbed` writes a buffer at those positions of a copy of another.

* `strided` is the entry of `Op.slice` along any axes with any positive steps: one strided read,
  whose pullback writes the cotangent at the positions it read into zeros.
* `pad` is the entry of `Op.pad`: the scalar `value` broadcast to the output, the input written at
  `low + (interior + 1) * i` along every axis. The input's pullback reads the cotangent at those
  positions, and the value's sums the cotangent with them replaced by zeros (`Buffer.reduceSum`,
  ATen's sum, in its own order where the CPU rule adds in row-major order).
* `concat` is the entry of `Op.cat` of any number of inputs along any axis: each input written at
  its offset along the axis, each pullback the cotangent read at that block.

Two more entries compose other native calls:

* `scatterReplace` is the entry of `Op.scatter .replace` (ONNX's ScatterND and ScatterElements
  without a reduction): every output entry, and every entry of both pullbacks, is a copy that the
  native gather (`Buffer.gatherOuter`) reads at positions computed on the host from the index
  storage, so the bits are the rule's.
* `cumsum` is the entry of `Op.cumsum` in the left fold: the prefixes along the axis by one device
  addition per index from `+0`, in the rule's order, so the bits are the rule's.

The native calls take binary16, bfloat16, binary32 and binary64 buffers, not buffers of a configured
scalar format. Their checks of shapes and positions abort on input that the operator's type rules
out, as other pure kernels do. Every start and step reaches them clamped to the extent of its axis
(`clamped`), which keeps every position read or written, so a step of any size (an ONNX Slice step
of `2^63 - 1`, say) never meets the interface's `UInt32` bound.
-/

public section

open TorchLean.Shape (size)

namespace TorchLean
namespace LibTorch
namespace OpKernel

open Backend.LibTorch Coverage
open TorchLean.Tape (Node)

/-- A shape as the dimension array of the native interface, every extent checked against its
`UInt32`. -/
private def dims (opName : String) (s : Shape) : Result (Array Nat) := do
  Tape.validateU32Dimensions opName s.toArray
  pure s.toArray

/-- The starts and steps of the positions `starts[a] + steps[a] * i` in a buffer of shape `s`, as
the native calls take them: each start clamped to at most the extent `n` of its axis and each step
to `[1, max n 1]`. A native call reads them only where every axis has an entry; an axis with an
entry has its start below `n`, and one with two entries or more also its step, so the clamp keeps
every position, and with one entry the step is not read. Each value is then at most an extent of
`s`. -/
private def clamped (s : Shape) (starts steps : Array Nat) : Array Nat × Array Nat :=
  ((starts.zip s.toArray).map fun (start, n) => min start n,
    (steps.zip s.toArray).map fun (step, n) => max 1 (min step n))

/-- The node reading `x`, of shape `s`, at `starts[a] + steps[a] * i` for `i < out.extent a` along
every axis `a`, as a value of shape `out`, with the positions `clamped` to `s`. Its pullback
writes the cotangent at those positions of zeros of shape `s`. -/
def stridedNode (s out : Shape) (starts steps : Array Nat) (t : Tape SomeBuffer) (name : String)
    (x : Nat) : Result (Node SomeBuffer) := do
  let source ← dims name s
  let counts ← dims name out
  let some n := Bytes.toUInt32? (size s) | throw SomeBuffer.tooLarge
  let (starts, steps) := clamped s starts steps
  Tape.unary t name x s out (fun x => Buffer.stridedSlice x source starts steps counts)
    fun _x dLdy => Buffer.stridedEmbed (Buffer.zerosLike dLdy n) dLdy source starts steps counts

/-- The entry of `Op.slice dims starts stops steps`: along `dims[k]` the indices
`starts[k] + steps[k] * i` below `stops[k]`, the other axes whole (`Shape.valueAt` gives each
axis its start and step, `0` and `1` for an axis not listed). One strided read. -/
def strided {s : Shape} (axes : List (Fin s.rank)) (starts stops steps : List Nat) :
    OpKernel [.value s] [.value (s.slice axes starts stops steps)] :=
  ofResult (viewContract "slice" (full "TorchLeanTest.CUDA.Layout") .torchLeanTape)
      fun t name (x, ()) =>
    let along (values : List Nat) (default : Nat) : Array Nat :=
      ((List.finRange s.rank).map (Shape.valueAt axes values default)).toArray
    stridedNode s (s.slice axes starts stops steps) (along starts 0) (along steps 1) t name x

/-- The entry of `Op.pad low high interior`: the scalar `value` broadcast to the padded shape, with
the input written at `low d + (interior d + 1) * i` along every axis `d` (`clamped` to the padded
shape, so an interior padding of any size along an axis of one entry is never read). The input's
pullback reads the cotangent there; the value's is the sum of the cotangent with those entries
replaced by zeros, by the device's sum. -/
def pad {s : Shape} (low high interior : Fin s.rank → Nat) :
    OpKernel [.value s, .value []] [.value (s.pad low high interior)] :=
  ofResult (viewContract "pad" (full "TorchLeanTest.CUDA.Layout") .torchLeanTape)
      fun t name (x, v, ()) => do
    let out := s.pad low high interior
    let whole ← dims name out
    let counts ← dims name s
    let (starts, steps) := clamped out ((List.finRange s.rank).map low).toArray
      ((List.finRange s.rank).map fun d => interior d + 1).toArray
    let some n := Bytes.toUInt32? (size s) | throw SomeBuffer.tooLarge
    Tape.binary t name x v s [] out
      (fun x v => Buffer.stridedEmbed (broadcastScalarToShape v out) x whole starts steps counts)
      (fun _x _v dLdy => Buffer.stridedSlice dLdy whole starts steps counts)
      fun x _v dLdy =>
        Buffer.reduceSum (Buffer.stridedEmbed dLdy (Buffer.zerosLike x n) whole starts steps counts)

/-- The entry of `Op.cat dim sizes`, any number of inputs: input `k` written at offset
`sizes[0] + ... + sizes[k - 1]` along `dim` of zeros of the output's shape, every position written
once. Input `k`'s pullback reads its block of the cotangent. -/
def concat {s : Shape} (dim : Fin s.rank) (sizes : List Nat) :
    OpKernel (sizes.map fun n => .value (s.set dim n)) [.value (s.set dim sizes.sum)] :=
  ofResult (viewContract "concat" (full "TorchLeanTest.CUDA.Layout") .torchLeanTape)
      fun t name args => do
    let out := s.set dim sizes.sum
    let whole ← dims name out
    let ids := (Port.Args.refs (κ := Nat) (fun id => id) _ args).filterMap id
    unless ids.length == sizes.length do
      throw s!"autograd: cuda: {name}: an input is not a tape node"
    let offsets :=
      (sizes.foldl (fun (acc : List Nat) n => acc ++ [acc.getLastD 0 + n]) [0]).dropLast
    let blocks ← (sizes.zip offsets).mapM fun (n, offset) => do
      let counts ← dims name (s.set dim n)
      let starts := ((List.finRange s.rank).map fun d => if d = dim then offset else 0).toArray
      pure (s.set dim n, starts, counts)
    let ones := Array.replicate s.rank 1
    let inputs ← (ids.zip blocks).mapM fun (id, (shape, _)) => Tape.requireValue t id shape
    let some first := inputs.head? | throw s!"autograd: cuda: {name}: no inputs"
    let some total := Bytes.toUInt32? (size out) | throw SomeBuffer.tooLarge
    let value := (inputs.zip blocks).foldl
      (fun acc (x, (_, starts, counts)) => Buffer.stridedEmbed acc x whole starts ones counts)
      (Buffer.zerosLike first total)
    pure <| Tape.node t name { shape := out, buffer := value } ids.toArray fun g flags =>
      pure <| Tape.pick flags <| (blocks.zipIdx.map fun ((shape, starts, counts), k) =>
        (k, shape, fun _ => Buffer.stridedSlice g whole starts ones counts)).toArray

/-- The replacing scatter as one node whose entries are all copies: output entry `p` is the last
update landing on `p` in update order (update `(i, j)` lands at `bases[i] + rests[j]`, the
positions of the sum scatter's entry), or the entry of `base` where none lands. The host computes,
from the index storage, the position that each output entry copies in `base` followed by the
updates, and the native gather reads them there (`Buffer.gatherOuter` of `Buffer.concat`). The
pullbacks read the cotangent followed by one `+0` the same way: `base` receives the cotangent where
no update lands and `+0` where one does (`Tensor.scatter .replace` of zeros, the rule's), and an
update the cotangent at its landing position where no later update lands there and `+0` otherwise
(`Tensor.scatterBackwardUpdates .replace`). Values and gradients are copies, so they have the bits
of the rule's. -/
def scatterReplace {s t : Shape} (dims : List (Fin s.rank)) (_h : dims.Nodup) :
    OpKernel [.value s, .index (dims.map s.extent) t, .value (t ++ s.eraseAxes dims)] [.value s] :=
  ofResult (primitiveContract "scatter" (full "TorchLeanTest.CUDA.Indexing")
      "Each output entry copies the last update landing on it, or the base entry where none does."
      ("The VJP copies each output gradient to the entry that output entry copies, and gives +0 " ++
        "to the base entries and updates that a later update overwrites.")
      .torchLeanTape .notApplicable) fun tape name (base, indices, updates, ()) => do
    let updateShape := t ++ s.eraseAxes dims
    let entries ← SomeBuffer.numelU32 s
    let count ← SomeBuffer.numelU32 updateShape
    let some joined := Bytes.toUInt32? (entries.toNat + count.toNat) | throw SomeBuffer.tooLarge
    let some padded := Bytes.toUInt32? (entries.toNat + 1) | throw SomeBuffer.tooLarge
    let indices ← Tape.hostData name indices
    -- The positions below are derived once for index data that do not change
    -- (`Shape.Positions.memo`).
    let key := s!"scatterReplace {dims} {s} {t}"
    let bases := Shape.Positions.memo indices key fun _ => Shape.scatterBases dims indices
    let rests := Shape.gatherRests s dims ([] : List (Fin s.rank × Fin t.rank))
    let n := entries.toNat
    -- `source[p]`: the position in `base ++ updates` that output entry `p` copies, the later
    -- update of two landing on `p` written last.
    let source := Shape.Positions.memo indices (key ++ " source") fun _ =>
      bases.zipIdx.foldl (init := Array.range n) fun acc (b, i) =>
        rests.zipIdx.foldl (init := acc) fun acc (r, j) => acc.set! (b + r) (n + i * rests.size + j)
    let baseRead := Shape.Positions.memo indices (key ++ " base") fun _ =>
      source.mapIdx fun p q => if q == p then p else n
    let updateRead := Shape.Positions.memo indices (key ++ " updates") fun _ =>
      Array.ofFn fun u : Fin count.toNat =>
        let p := bases.getD (u.val / rests.size) 0 + rests.getD (u.val % rests.size) 0
        if source.getD p 0 == n + u.val then p else n
    let read (g : Buffer) (positions : Array Nat) : Buffer :=
      Buffer.gatherOuter (Buffer.concat g (Buffer.zerosLike g 1) entries 1) padded positions #[0]
    Tape.binary tape name base updates s updateShape s
      (fun base updates =>
        Buffer.gatherOuter (Buffer.concat base updates entries count) joined source #[0])
      (fun _ _ gradient => read gradient baseRead)
      fun _ _ gradient => read gradient updateRead

/-- The flat buffers `parts`, each with its entry count, joined in order by rounds that join
neighbours pairwise with the native one-dimensional concatenation (`Buffer.concat`), so each entry
is copied once per round; `fuel` bounds the rounds, and `parts.size` rounds suffice. `empty` is the
result of no parts. -/
private def joinFlat (empty : Buffer) : Nat → Array (Buffer × UInt32) → Buffer
  | 0, level => (level[0]?.map Prod.fst).getD empty
  | fuel + 1, level =>
    if level.size ≤ 1 then (level[0]?.map Prod.fst).getD empty
    else joinFlat empty fuel <| (Array.range ((level.size + 1) / 2)).map fun i =>
      match level[2 * i]?, level[2 * i + 1]? with
      | some (a, n), some (b, m) => (Buffer.concat a b n m, n + m)
      | some part, none => part
      | none, _ => (empty, 0)

/-- The cumulative sum along `dim` in the left fold (`Op.cumsum dim .leftFold`, `Tensor.cumsum`) as
one node. Adjacent swaps move `dim` to the front, as the `slice` entry moves it, where index `k`
along `dim` is the run of the `inner` entries from `k * inner` (`Buffer.slice`); the prefix at `k`
is the prefix at `k - 1` plus that run, from `+0`, one rounded device addition per index in the
rule's order, and the prefixes are joined in index order (`joinFlat`) and moved back. The pullback
is the same fold of the cotangent from the last index down (`Tensor.cumsumBackward`). Both have the
bits of the rule's. The swaps read native values, so the entry takes native binary16, bfloat16,
binary32 and binary64 buffers only. -/
def cumsum {s : Shape} (dim : Fin s.rank) : OpKernel [.value s] [.value s] :=
  ofResult (primitiveContract "cumsum" (full "TorchLeanTest.CUDA.Layout")
      "Each entry is the left fold of its prefix along the axis from +0, in index order."
      "The VJP is the left fold of the cotangent's suffix from +0, from the last index down."
      .torchLeanTape (.fixed .leftFold)) fun t name (x, ()) => do
    let n := s.extent dim
    let total ← SomeBuffer.numelU32 s
    let inner := Shape.size (s.eraseIdx dim)
    let some inner32 := Bytes.toUInt32? inner | throw SomeBuffer.tooLarge
    let steps ← Buffer.checkedSwapSteps s.rank (Buffer.moveAxisToFrontDepths dim.val)
    let front : Shape := .dim n (s.eraseIdx dim)
    -- The folds of the runs at the indices `order`, each prefix stored at its own index.
    let scan (b : Buffer) (order : List Nat) : Buffer :=
      if total = 0 then Buffer.copy b else
      let moved := Buffer.applySwaps b s steps
      let (_, prefixes) := order.foldl (init := (Buffer.zerosLike moved inner32,
          Array.replicate n moved)) fun (acc, out) k =>
        let next := Buffer.add acc (Buffer.slice moved total (k * inner).toUInt32 inner32)
        (next, out.set! k next)
      Buffer.applySwaps (joinFlat moved n (prefixes.map (·, inner32))) front steps.reverse
    Tape.unary t name x s s (fun x => scan x (List.range n))
      fun _x dLdy => scan dLdy (List.range n).reverse

end OpKernel
end LibTorch
end TorchLean
