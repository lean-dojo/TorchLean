/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness.CUDA
public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.NN.LibTorch.Indexing
public import TorchLean.NN.Tape.Apply
public meta import TorchLean.NN.LibTorch.Indexing

/-!
# Gather, embedding, flip and scatter on CUDA against the CPU tape

The CUDA entries of `Op.gather`, `Op.indexAt`, `Op.embedding`, `Op.flip` and
`Op.scatter` by sum, maximum and minimum against the CPU tape in `Float32`, values and gradients
bit for bit,
with deterministic reductions unless said otherwise. The fixtures select along each axis of a rank-3
tensor with repeated indices and take one index along an axis (the eager `indexAt`), also with
negative zeros in the cotangent, on a one-entry input and on an empty one. They gather along one
axis without batch pairs, along two axes with a batch pair and along unsorted axes. They reverse a
rank-3 tensor along one axis, along two, along an axis listed twice and along none, also with
negative zeros in the cotangent, and reverse an empty one. They look up table rows at a matrix of
repeated token ids, also with negative zeros in the cotangent, and at no ids. They run a sum scatter
through index tuples over both axes of a matrix and one along a single axis, both onto a nonzero
base with an index repeated three times. They run maximum and minimum scatters along the rows of a
matrix with ties between the base and the updates, `+0` against `-0`, a NaN update and an
untouched row, with deterministic reductions and without (the device's compare-and-swap fold).
The remaining fixtures are an empty selection, negative zeros, a cancellation that only an ordered
fold keeps, an aliased base and updates, and replacing scatters (ONNX's ScatterND and
ScatterElements without a reduction) along one axis and through index tuples over both axes, with
repeated indices, where the last update wins and the earlier ones and the overwritten base entries
receive `+0`. Without deterministic reductions, two gathers along a non-leading axis keep the CPU
tape's bits and upload at most the `count + rows` positions of the outer sum forward and backward,
not one per output entry (`Buffer.gatherOuter`). Raw outer positions whose two numbers sum past
`2 ^ 63` read `+0` and are dropped by the scatters, as positions past the end are. The CUDA entries
are tested on these fixtures only.
The adjacent swaps that move an axis to the front take each depth once, for the native swap and the
Lean shape alike, and on a rank-3 buffer reject depth `2`, which has no axis after it.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace CUDA
namespace Indexing

open TorchLean.Tensor

/-- A `Float32` tensor of shape `s` with distinct entries whose sums round. -/
def ramp (s : Shape) (offset : Float) : Tensor Float32 s :=
  Tensor.ofFlatFn fun i => (Float.ofNat i.val * 0.37 + offset).toFloat32

/-- The bits of the entries of a `Float32` tensor, row-major. -/
def bits {s : Shape} (x : Tensor Float32 s) : Array UInt32 :=
  (x.to (Array Float32)).map Float32.toBits

/-- A device buffer holding a `Float32` tensor. -/
def buffer {s : Shape} (x : Tensor Float32 s) : LibTorch.SomeBuffer :=
  { shape := s, buffer :=
                  LibTorch.Buffer.ofFloatArray ⟨(x.to (Array Float32)).map Float32.toFloat⟩ }

/-- The bits of a device buffer of `Float32` entries. -/
def deviceBits (b : LibTorch.Buffer) : Array UInt32 :=
  (LibTorch.Buffer.toFloatArray b).data.map fun v => v.toFloat32.toBits

/-- The gradient of node `id` on a CPU tape. -/
def cpuGrad {s : Shape} (grads : Array (Tape.Value Float32)) (id : Nat) :
    IO (Tensor Float32 s) := do
  let some g := grads[id]?.map (·.toSomeTensor) |
    throw <| IO.userError s!"gather test: no gradient at {id}"
  if h : g.shape = s then pure (g.cast h)
  else throw <| IO.userError s!"gather test: gradient shape at {id}"

/-- Fail unless the CPU and CUDA bits agree. -/
def same (label : String) (host cuda : Array UInt32) : IO Unit :=
  unless host == cuda do
    throw <| IO.userError s!"{label}: CUDA bits {cuda} differ from the CPU tape's {host}"

/-- A vector of `count` indices below `n` from `values`. -/
def indexVector (n count : Nat) (h : 0 < n) (values : List Nat) : Tensor (Fin n) [count] :=
  Tensor.ofFlatFn fun i => ⟨values.getD i.val 0 % n, Nat.mod_lt _ h⟩

/-- A gather-shaped operator `op` (an operand and an index input) on the CPU and CUDA tapes: the
value and the operand's pullback of `seed` must have the same bits on both. -/
def checkGather {s t out : Shape} {bounds : List Nat} (label : String)
    (op : Op [.value s, .index bounds t] [.value out])
    (index : Tensor (Port.IndexTuple bounds) t) (seed : Tensor Float32 out := ramp out 0.3) :
    IO Unit := do
  let x := ramp s (-1.1)
  let (host, xId) := Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float32))) (.ofTensor x)
  let (host, yId, ()) ← IO.ofExcept (Tape.apply host label op (xId, .data index, ()))
  let y ← IO.ofExcept (Tape.requireValue (α := Float32) (t := host) (s := out) yId)
  let grads ← IO.ofExcept (Tape.backwardDenseAll host yId (Tape.Value.ofTensor seed))
  let dx ← cpuGrad (s := s) grads xId
  let (device, xIdc) := Tape.leaf (t := Tape.empty) (buffer x)
  let (device, yIdc) ← Harness.CUDA.record device label op (xIdc, .data index, ())
  let yc ← IO.ofExcept (LibTorch.Tape.requireValue (t := device) yIdc out)
  let gradsc ← IO.ofExcept (Tape.backwardDenseAll (t := device) yIdc (buffer seed))
  let some dxc := gradsc[xIdc]? | throw <| IO.userError s!"{label}: no CUDA gradient"
  same s!"{label} forward" (bits y) (deviceBits yc)
  same s!"{label} pullback" (bits dx) (deviceBits dxc.buffer)

/-- A sum scatter `op` (a base, an index input and the updates) on the CPU and CUDA tapes: the value
and the pullbacks to the base and the updates must have the same bits on both. -/
def checkScatter {s t u : Shape} {bounds : List Nat} (label : String)
    (op : Op [.value s, .index bounds t, .value u] [.value s])
    (index : Tensor (Port.IndexTuple bounds) t) (base : Tensor Float32 s := ramp s (-2.3))
    (updates : Tensor Float32 u := ramp u 0.7) : IO Unit := do
  let seed := ramp s 0.1
  let (host, baseId) := Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float32))) (.ofTensor base)
  let (host, updatesId) := Tape.leaf (t := host) (.ofTensor updates)
  let (host, yId, ()) ← IO.ofExcept (Tape.apply host label op (baseId, .data index, updatesId, ()))
  let y ← IO.ofExcept (Tape.requireValue (α := Float32) (t := host) (s := s) yId)
  let grads ← IO.ofExcept (Tape.backwardDenseAll host yId (Tape.Value.ofTensor seed))
  let dBase ← cpuGrad (s := s) grads baseId
  let dUpdates ← cpuGrad (s := u) grads updatesId
  let (device, baseIdc) := Tape.leaf (t := Tape.empty) (buffer base)
  let (device, updatesIdc) := Tape.leaf (t := device) (buffer updates)
  let (device, yIdc) ← Harness.CUDA.record device label op (baseIdc, .data index, updatesIdc, ())
  let yc ← IO.ofExcept (LibTorch.Tape.requireValue (t := device) yIdc s)
  let gradsc ← IO.ofExcept (Tape.backwardDenseAll (t := device) yIdc (buffer seed))
  let some dBasec := gradsc[baseIdc]? | throw <| IO.userError s!"{label}: no CUDA base gradient"
  let some dUpdatesc := gradsc[updatesIdc]? |
    throw <| IO.userError s!"{label}: no CUDA update gradient"
  same s!"{label} forward" (bits y) (deviceBits yc)
  same s!"{label} base pullback" (bits dBase) (deviceBits dBasec.buffer)
  same s!"{label} update pullback" (bits dUpdates) (deviceBits dUpdatesc.buffer)

/-- The `Float32` tensor of `values` in row-major order, zero past their end. -/
def floats {s : Shape} (values : Array Float) : Tensor Float32 s :=
  Tensor.ofFlatFn fun i => (values.getD i.val 0).toFloat32

/-- Negative zeros at the even positions of a `Float32` tensor, distinct values at the odd ones. -/
def signedZeros (s : Shape) : Tensor Float32 s :=
  Tensor.ofFlatFn fun i =>
    if i.val % 2 = 0 then (-0.0 : Float).toFloat32 else (Float.ofNat i.val * 0.37).toFloat32

/-- One index along `dim`, as the eager `indexAt` records it on each device (`Op.indexAt`). -/
def checkIndexAt (s : Shape) (dim : Fin s.rank) (index : Fin (s.extent dim))
    (seed : Tensor Float32 (s.eraseIdx dim) := ramp (s.eraseIdx dim) 0.3)
    (label : String := s!"select(axis={dim.val}, index={index.val})") : IO Unit := do
  let op := Op.indexAt dim index
  let x := ramp s (-1.1)
  let (host, xId) := Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float32))) (.ofTensor x)
  let (host, yId, ()) ← IO.ofExcept (Tape.apply host label op (xId, ()))
  let y ← IO.ofExcept (Tape.requireValue (α := Float32) (t := host) (s := s.eraseIdx dim) yId)
  let grads ← IO.ofExcept (Tape.backwardDenseAll host yId (Tape.Value.ofTensor seed))
  let dx ← cpuGrad (s := s) grads xId
  let (device, xIdc) := Tape.leaf (t := Tape.empty) (buffer x)
  let (device, yIdc) ← Harness.CUDA.record device label op (xIdc, ())
  let yc ← IO.ofExcept (LibTorch.Tape.requireValue (t := device) yIdc (s.eraseIdx dim))
  let gradsc ← IO.ofExcept (Tape.backwardDenseAll (t := device) yIdc (buffer seed))
  let some dxc := gradsc[xIdc]? | throw <| IO.userError s!"{label}: no CUDA gradient"
  same s!"{label} forward" (bits y) (deviceBits yc)
  same s!"{label} pullback" (bits dx) (deviceBits dxc.buffer)

/-- Reversal along `dims` on the CPU and CUDA tapes (`Op.flip`): the value and the pullback of
`seed`, the seed flipped along the same axes, must have the same bits on both. -/
def checkFlip (s : Shape) (dims : List (Fin s.rank)) (seed : Tensor Float32 s := ramp s 0.3)
    (label : String := s!"flip(dims={dims.map Fin.val})") : IO Unit := do
  let op := Op.flip dims
  let x := ramp s (-1.1)
  let (host, xId) := Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float32))) (.ofTensor x)
  let (host, yId, ()) ← IO.ofExcept (Tape.apply host label op (xId, ()))
  let y ← IO.ofExcept (Tape.requireValue (α := Float32) (t := host) (s := s) yId)
  let grads ← IO.ofExcept (Tape.backwardDenseAll host yId (Tape.Value.ofTensor seed))
  let dx ← cpuGrad (s := s) grads xId
  let (device, xIdc) := Tape.leaf (t := Tape.empty) (buffer x)
  let (device, yIdc) ← Harness.CUDA.record device label op (xIdc, ())
  let yc ← IO.ofExcept (LibTorch.Tape.requireValue (t := device) yIdc s)
  let gradsc ← IO.ofExcept (Tape.backwardDenseAll (t := device) yIdc (buffer seed))
  let some dxc := gradsc[xIdc]? | throw <| IO.userError s!"{label}: no CUDA gradient"
  same s!"{label} forward" (bits y) (deviceBits yc)
  same s!"{label} pullback" (bits dx) (deviceBits dxc.buffer)

/-- A sum scatter whose updates are its base, one node in both inputs. -/
def checkScatterAliased {s t : Shape} {bounds : List Nat} (label : String)
    (op : Op [.value s, .index bounds t, .value s] [.value s])
    (index : Tensor (Port.IndexTuple bounds) t) : IO Unit := do
  let x := ramp s (-2.3)
  let seed := ramp s 0.1
  let (host, xId) := Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float32))) (.ofTensor x)
  let (host, yId, ()) ← IO.ofExcept (Tape.apply host label op (xId, .data index, xId, ()))
  let y ← IO.ofExcept (Tape.requireValue (α := Float32) (t := host) (s := s) yId)
  let grads ← IO.ofExcept (Tape.backwardDenseAll host yId (Tape.Value.ofTensor seed))
  let dx ← cpuGrad (s := s) grads xId
  let (device, xIdc) := Tape.leaf (t := Tape.empty) (buffer x)
  let (device, yIdc) ← Harness.CUDA.record device label op (xIdc, .data index, xIdc, ())
  let yc ← IO.ofExcept (LibTorch.Tape.requireValue (t := device) yIdc s)
  let gradsc ← IO.ofExcept (Tape.backwardDenseAll (t := device) yIdc (buffer seed))
  let some dxc := gradsc[xIdc]? | throw <| IO.userError s!"{label}: no CUDA gradient"
  same s!"{label} forward" (bits y) (deviceBits yc)
  same s!"{label} pullback" (bits dx) (deviceBits dxc.buffer)

/-- Index selection along `dim`, as a gather through the indices of `Tensor.selectIndices`. -/
def checkSelect (s : Shape) (dim : Fin s.rank) (count : Nat)
    (indices : Tensor (Fin (s.axisSize dim)) [count]) : IO Unit :=
  checkGather s!"index_select(axis={dim.val})"
    (Op.gather (s.selectDims dim) (s.selectBatch dim count)
      (Shape.GatherValid.select s dim count))
    (Tensor.map (fun tuple => tuple ⟨0, Nat.one_pos⟩) (Tensor.selectIndices dim indices))

/-- The index tuples of a gather along axes `2` then `0`: `(2 * i + 1) % 4` and `i % 3`. -/
def reversedIndices : Tensor (Port.IndexTuple [4, 3]) [5] :=
  Tensor.ofFlatFn fun i => fun k =>
    ⟨(if k.val = 0 then 2 * i.val + 1 else i.val) % ([4, 3] : List Nat).get k,
      Nat.mod_lt _ (by revert k; decide)⟩

/-- The index tuples of the two-axis gather: rows `i % 3` and columns `(i / 2) % 4`. -/
def pairIndices : Tensor (Port.IndexTuple [3, 4]) [2, 3] :=
  Tensor.ofFlatFn fun i => fun k =>
    ⟨(if k.val = 0 then i.val % 3 else (i.val / 2) % 4) % ([3, 4] : List Nat).get k,
      Nat.mod_lt _ (by revert k; decide)⟩

/-- The raw outer positions of one-entry buffers at `base = rest = #[2 ^ 62]`, each number below
the runtime's limit `2 ^ 63` and their sum not, with deterministic reductions and without: the sum
is a position past the end, so the gather reads `+0`, the sum and maximum scatters leave the base
as it was, and the maximum's pullback gives the base its whole cotangent and the update `+0`.
Unclamped, the sum wrapped to a negative position, which reached the device's `index_select`. The
sum scatter of binary16 and bfloat16 buffers, whose ordered form reads the positions on the host,
also leaves the base as it was. -/
def checkOuterOverflow (deterministic : Bool) : IO Unit := do
  LibTorch.setDeterministic deterministic
  let x ← LibTorch.Buffer.ofFloatArrayIO ⟨#[3]⟩
  let v ← LibTorch.Buffer.ofFloatArrayIO ⟨#[5]⟩
  let g ← LibTorch.Buffer.ofFloatArrayIO ⟨#[2]⟩
  let far : Array Nat := #[2 ^ 62]
  let read ← LibTorch.Buffer.toFloatArrayIO (LibTorch.Buffer.gatherOuter x 1 far far)
  let added ← LibTorch.Buffer.toFloatArrayIO (LibTorch.Buffer.scatterAddOuter x v 1 far far)
  let y := LibTorch.Buffer.scatterExtremumOuter x v 1 far far true
  let maxed ← LibTorch.Buffer.toFloatArrayIO y
  let (dx, dv) := LibTorch.Buffer.scatterExtremumOuterBackward x v y g 1 far far
  let dx ← LibTorch.Buffer.toFloatArrayIO dx
  let dv ← LibTorch.Buffer.toFloatArrayIO dv
  unless read.data == #[0] && added.data == #[3] && maxed.data == #[3] && dx.data == #[2] &&
      dv.data == #[0] do
    throw <| IO.userError s!"outer positions summing past 2^63, deterministic {deterministic}: \
      gather {read.data}, sum {added.data}, maximum {maxed.data}, pullbacks {dx.data} and \
      {dv.data}"
  for dtype in [LibTorch.DType.float16, .bfloat16] do
    let x ← LibTorch.Buffer.ofFloatArrayIO ⟨#[3]⟩ dtype
    let v ← LibTorch.Buffer.ofFloatArrayIO ⟨#[5]⟩ dtype
    let added ← LibTorch.Buffer.toFloatArrayIO (LibTorch.Buffer.scatterAddOuter x v 1 far far)
    unless added.data == #[3] do
      throw <| IO.userError s!"outer positions summing past 2^63 in {repr dtype}, deterministic \
        {deterministic}: sum {added.data}, not #[3]"

/-- A gather-shaped operator `op` without deterministic reductions, whose index entries read
distinct positions: the value and the pullback have the bits of the CPU tape's (each position
receives one update, so the device's atomic additions are exact), and the forward and the backward
each upload at most the `entries + rest` numbers of the outer sum (`Buffer.gatherOuter`), where
`entries` is the number of index entries and `rest` the number of entries of the remaining axes.
The entry that computed one position per output entry on the host uploaded
`8 * entries * rest` bytes. -/
def checkOuterUploads {s t out : Shape} {bounds : List Nat} (label : String)
    (op : Op [.value s, .index bounds t] [.value out])
    (index : Tensor (Port.IndexTuple bounds) t) (entries rest : Nat) : IO Unit := do
  let x := ramp s (-1.1)
  let seed := ramp out 0.3
  let (host, xId) := Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float32))) (.ofTensor x)
  let (host, yId, ()) ← IO.ofExcept (Tape.apply host label op (xId, .data index, ()))
  let y ← IO.ofExcept (Tape.requireValue (α := Float32) (t := host) (s := out) yId)
  let grads ← IO.ofExcept (Tape.backwardDenseAll host yId (Tape.Value.ofTensor seed))
  let dx ← cpuGrad (s := s) grads xId
  -- Upload the operand and the seed before counting.
  let xBuffer ← LibTorch.Buffer.ofFloatArrayIO ⟨(x.to (Array Float32)).map Float32.toFloat⟩
  let seedBuffer ← LibTorch.Buffer.ofFloatArrayIO ⟨(seed.to (Array Float32)).map Float32.toFloat⟩
  let (device, xIdc) := Tape.leaf (t := Tape.empty)
    ({ shape := s, buffer := xBuffer } : LibTorch.SomeBuffer)
  let ((device, yIdc), forward) ←
    Harness.CUDA.uploadedBy (Harness.CUDA.record device label op (xIdc, .data index, ()))
  let (gradsc, backward) ← Harness.CUDA.uploadedBy do
    IO.ofExcept (← IO.lazyPure fun _ => Tape.backwardDenseAll (t := device) yIdc
      ({ shape := out, buffer := seedBuffer } : LibTorch.SomeBuffer))
  let yc ← IO.ofExcept (LibTorch.Tape.requireValue (t := device) yIdc out)
  let some dxc := gradsc[xIdc]? | throw <| IO.userError s!"{label}: no CUDA gradient"
  same s!"{label} forward" (bits y) (deviceBits yc)
  same s!"{label} pullback" (bits dx) (deviceBits dxc.buffer)
  let bound := 8 * (entries + rest)
  unless forward ≤ bound && backward ≤ bound do
    throw <| IO.userError s!"{label}: uploaded {forward} bytes forward and {backward} backward, \
      more than the {bound} bytes of the outer-sum vectors ({8 * entries * rest} would be one \
      position per output entry)"

#guard match LibTorch.Buffer.checkedSwapSteps 3 [1, 0] with
  | .ok steps => steps == [1, 0]
  | .error _ => false
#guard match LibTorch.Buffer.checkedSwapSteps 3 [2] with
  | .ok _ => false
  | .error message => message == "autograd: cuda: an adjacent swap at depth 2 needs rank 4, not 3"

/-- Run the select, gather and scatter checks with deterministic algorithms on and cuDNN
benchmarking off, then restore both settings. -/
def run : IO Unit := do
  let previous ← LibTorch.getDeterministic
  let benchmark ← LibTorch.getCuDNNBenchmark
  LibTorch.setCuDNNBenchmark false
  LibTorch.setDeterministic true
  try
    let s : Shape := [3, 4, 2]
    checkSelect s ⟨0, by decide⟩ 5 (indexVector 3 5 (by decide) [2, 0, 2, 1, 2])
    checkSelect s ⟨1, by decide⟩ 5 (indexVector 4 5 (by decide) [3, 3, 0, 3, 1])
    checkSelect s ⟨2, by decide⟩ 5 (indexVector 2 5 (by decide) [1, 1, 0, 1, 1])
    checkIndexAt s ⟨1, by decide⟩ ⟨2, by decide⟩
    checkIndexAt s ⟨2, by decide⟩ ⟨0, by decide⟩
    -- The selected row keeps the cotangent's negative zeros and the other rows are `+0`, with
    -- zero rows after the selected row, on both sides of it and before it. A one-entry input has
    -- no zero rows and no swaps, and the last input has no entries.
    checkIndexAt s ⟨1, by decide⟩ ⟨0, by decide⟩ (seed := signedZeros _)
      (label := "select(axis=1, index=0) with negative-zero cotangents")
    checkIndexAt s ⟨1, by decide⟩ ⟨2, by decide⟩ (seed := signedZeros _)
      (label := "select(axis=1, index=2) with negative-zero cotangents")
    checkIndexAt s ⟨1, by decide⟩ ⟨3, by decide⟩ (seed := signedZeros _)
      (label := "select(axis=1, index=3) with negative-zero cotangents")
    checkIndexAt [1] ⟨0, by decide⟩ ⟨0, by decide⟩ (seed := signedZeros _)
      (label := "select of [1] with a negative-zero cotangent")
    checkIndexAt [0, 3, 2] ⟨1, by decide⟩ ⟨1, by decide⟩
    checkSelect s ⟨1, by decide⟩ 0 (indexVector 4 0 (by decide) [])
    -- Reversal along one axis, along two, along an axis listed twice (reversed once, as
    -- `Tensor.flip` says), along none (a copy), with negative-zero cotangents, and of an empty
    -- input.
    checkFlip s [⟨0, by decide⟩]
    checkFlip s [⟨1, by decide⟩, ⟨2, by decide⟩]
    checkFlip s [⟨1, by decide⟩, ⟨1, by decide⟩]
    checkFlip s []
    checkFlip s [⟨2, by decide⟩, ⟨0, by decide⟩] (seed := signedZeros _)
      (label := "flip(dims=[2, 0]) with negative-zero cotangents")
    checkFlip [0, 3, 2] [⟨1, by decide⟩]
    checkGather "gather(dims=[1])"
      (Op.gather (s := [3, 4, 2]) (t := [5]) [⟨1, by decide⟩] []
        ⟨by decide, by decide, by decide⟩)
      (indexVector 4 5 (by decide) [3, 3, 0, 3, 1])
    checkGather "gather(dims=[0, 2], batch=[(1, 0)])"
      (Op.gather (s := [3, 2, 4]) (t := [2, 3]) [⟨0, by decide⟩, ⟨2, by decide⟩]
        [(⟨1, by decide⟩, ⟨0, by decide⟩)] ⟨by decide, by decide, by decide⟩)
      pairIndices
    checkGather "gather(dims=[2, 0])"
      (Op.gather (s := [3, 2, 4]) (t := [5]) [⟨2, by decide⟩, ⟨0, by decide⟩] []
        ⟨by decide, by decide, by decide⟩)
      reversedIndices
    -- Negative-zero cotangents: the pullback starts from positive zeros, on both devices.
    checkGather "gather(dims=[1]) with negative-zero cotangents"
      (Op.gather (s := [3, 4, 2]) (t := [5]) [⟨1, by decide⟩] []
        ⟨by decide, by decide, by decide⟩)
      (indexVector 4 5 (by decide) [3, 3, 0, 3, 1])
      (seed := Tensor.ofFlatFn fun _ => (-0.0 : Float).toFloat32)
    -- Rows of a `[3, 4]` table at a `[2, 3]` matrix of token ids with repeats, so the pullback adds
    -- several cotangent rows into one table row and leaves one row at zero.
    let tokens : Tensor (Fin 3) [2, 3] :=
      Tensor.ofFlatFn fun i => ⟨[2, 0, 2, 2, 0, 0].getD i.val 0 % 3, Nat.mod_lt _ (by decide)⟩
    checkGather "embedding" (Op.embedding (num := 3) (dim := 4) (t := [2, 3])) tokens
    checkGather "embedding with negative-zero cotangents"
      (Op.embedding (num := 3) (dim := 4) (t := [2, 3])) tokens
      (seed := Tensor.ofFlatFn fun _ => (-0.0 : Float).toFloat32)
    checkGather "embedding of no ids" (Op.embedding (num := 3) (dim := 4) (t := [0]))
      (indexVector 3 0 (by decide) [])
    let base : Shape := [3, 4]
    let selected := indexVector 4 5 (by decide) [3, 3, 0, 3, 1]
    checkScatter "scatter_add(axis=1)"
      (Op.scatter (s := base) (t := base.set 1 5) (.reduce .sum) (List.finRange 2)
        (List.nodup_finRange _))
      (Tensor.map (Port.IndexTuple.ofAxisTuple base.extent _)
        (Tensor.selectSources (s := base) ⟨1, by decide⟩ selected))
    checkScatter "scatter(dims=[0])"
      (Op.scatter (s := [3, 2]) (t := [4]) (.reduce .sum) [⟨0, by decide⟩] (by decide))
      (indexVector 3 4 (by decide) [2, 0, 2, 2])
    -- An ordered fold keeps `(2^24 - 2^24) + 1 = 1`, and adding the updates in reverse gives `0`.
    let big : Float32 := (16777216.0 : Float).toFloat32
    checkScatter "scatter(dims=[0]) cancellation"
      (Op.scatter (s := [1]) (t := [2]) (.reduce .sum) [⟨0, by decide⟩] (by decide))
      (indexVector 1 2 (by decide) [0, 0])
      (base := Tensor.ofFlatFn fun _ => big)
      (updates := Tensor.ofFlatFn fun i =>
        if i.val = 0 then -big else (1.0 : Float).toFloat32)
    -- Negative zeros in the base, touched by negative-zero updates and untouched.
    checkScatter "scatter(dims=[0]) negative zeros"
      (Op.scatter (s := [3]) (t := [2]) (.reduce .sum) [⟨0, by decide⟩] (by decide))
      (indexVector 3 2 (by decide) [0, 0])
      (base := Tensor.ofFlatFn fun i =>
        if i.val < 2 then (-0.0 : Float).toFloat32 else (1.0 : Float).toFloat32)
      (updates := Tensor.ofFlatFn fun _ => (-0.0 : Float).toFloat32)
    checkScatterAliased "scatter(dims=[0]) aliased"
      (Op.scatter (s := [2, 2]) (t := [2]) (.reduce .sum) [⟨0, by decide⟩] (by decide))
      (indexVector 2 2 (by decide) [1, 1])
    -- Maximum and minimum scatters along the rows of a `[4, 2]` base, with an update tying the
    -- base, two updates tying each other and the base, `+0` against `-0`, a NaN update and an
    -- untouched row: the pullback splits each cotangent evenly among the tied participants.
    for deterministic in [true, false] do
      LibTorch.setDeterministic deterministic
      for (label, reduce) in [("scatter_amax", ReduceOp.max), ("scatter_amin", ReduceOp.min)] do
        checkScatter s!"{label}(dims=[0]), deterministic {deterministic}"
          (Op.scatter (s := [4, 2]) (t := [5]) (.reduce reduce) [⟨0, by decide⟩] (by decide))
          (indexVector 4 5 (by decide) [0, 1, 1, 0, 2])
          (base := floats #[1.0, -0.0, 3.0, 2.0, 5.0, 0.0, -1.0, 7.0])
          (updates := floats #[1.0, 0.0, 3.0, 2.5, 2.0, 2.5, 0.0 / 0.0, -1.0, 4.0, 0.0])
    LibTorch.setDeterministic true
    -- Replacing scatters: along the rows of a `[4, 3]` base with a row written three times and
    -- one row untouched, and through index tuples over both axes with a repeated tuple.
    checkScatter "scatter_replace(dims=[0])"
      (Op.scatter (s := [4, 3]) (t := [5]) .replace [⟨0, by decide⟩] (by decide))
      (indexVector 4 5 (by decide) [2, 0, 2, 3, 2])
    checkScatter "scatter_replace(dims=[0, 1])"
      (Op.scatter (s := base) (t := base.set 1 5) .replace (List.finRange 2)
        (List.nodup_finRange _))
      (Tensor.map (Port.IndexTuple.ofAxisTuple base.extent _)
        (Tensor.selectSources (s := base) ⟨1, by decide⟩ selected))
    -- Without deterministic reductions, positions formed on the device from the two vectors.
    LibTorch.setDeterministic false
    checkOuterUploads "gather(dims=[1]) of [256, 64] at 8 indices"
      (Op.gather (s := [256, 64]) (t := [8]) [⟨1, by decide⟩] [] ⟨by decide, by decide, by decide⟩)
      (indexVector 64 8 (by decide) [63, 1, 62, 2, 61, 3, 60, 4]) 8 256
    checkOuterUploads "gather(dims=[1]) of [3, 5] at 5 indices"
      (Op.gather (s := [3, 5]) (t := [5]) [⟨1, by decide⟩] [] ⟨by decide, by decide, by decide⟩)
      (indexVector 5 5 (by decide) [4, 3, 2, 1, 0]) 5 3
    checkOuterOverflow true
    checkOuterOverflow false
    IO.println <|
      "  gather, embedding, flip and scatter: CUDA entries match the CPU tape bit for bit"
  finally
    LibTorch.setDeterministic previous
    LibTorch.setCuDNNBenchmark benchmark

end Indexing
end CUDA
end TorchLeanTest
