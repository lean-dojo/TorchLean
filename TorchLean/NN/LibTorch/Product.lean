/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.OpKernel
public import TorchLean.CUDA.LibTorch.Broadcast

/-!
# CUDA entries of matrix products and contractions

The entries of `Op.matmul`, `Op.scaledMatmul` and `Op.contract`, each recorded as several nodes of
the CUDA tape around one batched product (`bmm`, the reproducible product or ATen's, with the scale
kept inside each contraction for `scaledMatmul`): `matmul` and `scaledMatmul` broadcast their batch
prefixes and view vectors as matrices (`matmulViews`), and `contraction` moves the batch, free and
contracted axes of each operand into place and views the operands as `[batch, rows, inner]` and
`[batch, inner, columns]`. Every product adds its terms in the order of the kernel it runs, not in
the left fold of the CPU rule, as the contracts say. `broadcastNode` is the
broadcast node that the products and the entry of `Op.broadcast` share.
-/

public section

open TorchLean.Shape (size)

namespace TorchLean
namespace LibTorch
namespace OpKernel

open Backend.LibTorch Coverage
open TorchLean.Tape (Node)

/-- Broadcast to `t` with the axes of `s` placed at `dims`, with a pullback that sums the cotangent
over the other axes natively. -/
@[inline] def broadcastNode {s t : Shape} (dims : Fin s.rank → Fin t.rank)
    (tape : Tape SomeBuffer) (name : String) (x : Nat) : Result (Node SomeBuffer) :=
  let inDims := s.toArray
  let outDims := t.toArray
  let axisMap := Broadcast.axisMap dims
  Tape.unary tape name x s t (fun x => Buffer.broadcastTo x inDims outDims axisMap)
    fun _x dLdy => Buffer.broadcastToBackward dLdy inDims outDims axisMap

/-- The batched product of `[batch, m, n]` and `[batch, n, p]` buffers, with the scale kept inside
each contraction when there is one, by the reproducible product when `reproducible`. A shared
operand (`sharedA`, `sharedB`) is one matrix, `[1, m, n]` or `[1, n, p]`, that every product reads
with no copy of it (`Buffer.bmmShared`); a scaled product has none. The pullbacks are the products
with the other operand transposed, scaled the same way, and the left (right) operand's cotangent is
then passed through `foldA` (`foldB`), which for a shared operand sums its `batch` matrices. -/
@[inline] private def bmm (reproducible : Bool) (batch m n p : Nat) (scale : Option Float)
    (sharedA sharedB : Bool) (foldA foldB : Buffer → Buffer) (t : Tape SomeBuffer) (a b : Nat) :
    Result (Node SomeBuffer) := do
  let some b32 := Bytes.toUInt32? batch | throw SomeBuffer.tooLarge
  let some m32 := Bytes.toUInt32? m | throw SomeBuffer.tooLarge
  let some n32 := Bytes.toUInt32? n | throw SomeBuffer.tooLarge
  let some p32 := Bytes.toUInt32? p | throw SomeBuffer.tooLarge
  let σ₁ : Shape := .dim (if sharedA then 1 else batch) (.dim m (.dim n .scalar))
  let σ₂ : Shape := .dim (if sharedB then 1 else batch) (.dim n (.dim p .scalar))
  let τ : Shape := .dim batch (.dim m (.dim p .scalar))
  let product (x y : Buffer) (m n p : UInt32) (sharedX sharedY : Bool) (tX tY : UInt32) :=
    if sharedX || sharedY then Buffer.bmmShared reproducible x y b32 m n p sharedX sharedY tX tY
    else Buffer.bmm reproducible x y b32 m n p tX tY
  Tape.binary t "bmm" a b σ₁ σ₂ τ
    (fun a b => match scale with
      | none => product a b m32 n32 p32 sharedA sharedB 0 0
      | some scale => Buffer.scaledProductEach reproducible a b b32 m32 n32 p32 scale)
    (fun _a b dLdy => foldA <| match scale with
      | none => product dLdy b m32 p32 n32 false sharedB 0 1
      | some scale =>
        Buffer.scaledProductEach reproducible dLdy b b32 m32 p32 n32 scale (transposeB := true))
    fun a _b dLdy => foldB <| match scale with
      | none => product a dLdy n32 m32 p32 sharedA false 1 0
      | some scale =>
        Buffer.scaledProductEach reproducible a dLdy b32 n32 m32 p32 scale (transposeA := true)

/-- Operand `x`, of shape `lead ++ inner`, as the product reads it broadcast to `batch ++ inner`:
the node, its shape, whether it is one matrix that every product reads, and the map of its cotangent
from the product. When `lead` has as many entries as `batch`, the broadcast copies each word once
and in order (its axis map is monotone), so `x` already holds its words and is returned with its own
shape, without a node, and its cotangent is the product's. When `lead` has one entry and
`shareable`, `x` is one matrix that every product reads, with no node and no copy, and its
cotangent, a matrix for each product, is summed by the broadcast's pullback. Otherwise the broadcast
is recorded, a copy. -/
private def matmulProgram.broadcastOperand {lead batch : Shape} (inner : Shape) (shareable : Bool)
    (cb : Shape.CanBroadcastTo lead batch) (x : Nat) :
    Recording (Nat × Shape × Bool × (Buffer → Buffer)) :=
  let dims := (Shape.CanBroadcastTo.concat_right inner cb).dims
  if lead.size == batch.size then pure (x, lead ++ inner, false, id)
  else if shareable && lead.size == 1 then
    pure (x, lead ++ inner, true, fun g =>
      Buffer.broadcastToBackward g (lead ++ inner).toArray (batch ++ inner).toArray
        (Broadcast.axisMap dims))
  else do
    let y ← Recording.append (broadcastNode dims · "broadcastTo" x)
    pure (y, batch ++ inner, false, id)

/-- The broadcast matrix product as at most six recorded nodes: each operand broadcast to the
common batch prefix when that expands it and it is not one matrix that every product reads
(`matmulProgram.broadcastOperand`; a scaled product reads none so), both viewed as
`[batch.size, rows, cols]`, or `[1, rows, cols]` for one matrix, the batched product, and the view
back to `batch ++ [m, p]`. -/
private def matmulProgram {batchA batchB batch : Shape} {m n p : Nat} (reproducible : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (scale : Option Float) (a b : Nat) :
    Recording Nat := do
  let (commonA, shapeA, sharedA, foldA) ←
    matmulProgram.broadcastOperand [m, n] scale.isNone broadcastA a
  let (commonB, shapeB, sharedB, foldB) ←
    matmulProgram.broadcastOperand [n, p] scale.isNone broadcastB b
  let flatA ← Recording.append
    (reshapeNode shapeA [if sharedA then 1 else batch.size, m, n] · "reshape" commonA)
  let flatB ← Recording.append
    (reshapeNode shapeB [if sharedB then 1 else batch.size, n, p] · "reshape" commonB)
  let flatOut ← Recording.append
    (bmm reproducible batch.size m n p scale sharedA sharedB foldA foldB · flatA flatB)
  Recording.append (reshapeNode [batch.size, m, p] (batch ++ [m, p]) · "reshape" flatOut)

/-- `matmulProgram` with vector operands, as `Op.matmul`'s rule reads them: a left vector (`lv`)
viewed as a one-row matrix and a right vector (`rv`) as a one-column matrix, the program, and the
result viewed without the axis of each vector. Two matrices get the program alone. -/
private def matmulViews {batchA batchB batch : Shape} {m n p : Nat} (reproducible lv rv : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (scale : Option Float) (a b : Nat) :
    Recording Nat := do
  let a ← if lv then
      Recording.append (reshapeNode (Shape.matmulLeft lv batchA m n) (batchA ++ [m, n]) ·
        "reshape" a)
    else pure a
  let b ← if rv then
      Recording.append (reshapeNode (Shape.matmulRight rv batchB n p) (batchB ++ [n, p]) ·
        "reshape" b)
    else pure b
  let c ← matmulProgram (m := m) (n := n) (p := p) reproducible broadcastA broadcastB scale a b
  if lv || rv then
    Recording.append (reshapeNode (batch ++ [m, p]) (Shape.matmulOut lv rv batch m p) ·
      "reshape" c)
  else pure c

/-- The entry of `Op.matmul`: `matmulViews` without a scale, the batched product of the reproducible
product or ATen's. -/
def matmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) :
    OpKernel [.value (Shape.matmulLeft lv batchA m n), .value (Shape.matmulRight rv batchB n p)]
      [.value (Shape.matmulOut lv rv batch m p)] :=
  ofProducts (primitiveContract "matmul" (full "TorchLeanTest.CUDA.Graph")
      "Matrix products agree with the row-major runtime contract."
      "Backward products are checked through autograd/runtime parity."
      .torchLeanTape .implementationDefined) fun reproducible _ (a, b, ()) =>
    matmulViews (m := m) (n := n) (p := p) reproducible lv rv broadcastA broadcastB none a b

/-- `matmul` with the frozen scale kept inside each contraction (`Buffer.scaledProductEach`) and
conservative range recovery from the original operands, decided for each matrix of the batch: a
flagged matrix is recomputed exactly and rounded once on the device, with no device
synchronization. Neither this execution path nor its VJP promises a fixed-left accumulation
schedule. -/
def scaledMatmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) :
    OpKernel [.value (Shape.matmulLeft lv batchA m n), .value (Shape.matmulRight rv batchB n p),
        .frozen []] [.value (Shape.matmulOut lv rv batch m p)] :=
  ofProducts (primitiveContract "scaled_matmul" (full "TorchLeanTest.CUDA.Graph")
      "ATen evaluates scaled matrix products; flagged range loss is recovered exactly on device."
      "TorchLean records scaled matrix cotangents with the same range-recovery boundary."
      .torchLeanTape .implementationDefined) fun reproducible _ (a, b, scale, ()) =>
    matmulViews (m := m) (n := n) (p := p) reproducible lv rv broadcastA broadcastB
      (some scale.item) a b


/-- The node of `x`, of shape `s`, with its axes moved: output axis `j` of shape `out` is the axis
`axisMap[j] - 1` of `x` (`Buffer.broadcastTo` with nothing to expand, a copy), and the cotangent
moved back. -/
private def moveNode (s out : Shape) (axisMap : Array Nat) (t : Tape SomeBuffer) (name : String)
    (x : Nat) : Result (Node SomeBuffer) :=
  Tape.unary t name x s out (fun x => Buffer.broadcastTo x s.toArray out.toArray axisMap)
    fun _x dLdy => Buffer.broadcastToBackward dLdy s.toArray out.toArray axisMap

/-- The entry of `Op.contract dims batchDims` as five nodes: the left operand's axes moved to the
batch axes, its free axes and its contracted axes, in that order, the right operand's to the batch
axes, its contracted axes and its free axes, both viewed as `[batch, rows, inner]` and
`[batch, inner, columns]`, the batched product, and its view as the output, whose axes are the batch
axes, then the free axes of each operand (`Shape.contract`). The pullbacks are those of the nodes:
the products of the cotangent with the other operand, moved back. -/
def contraction {s t : Shape} (dims batchDims : List (Fin s.rank × Fin t.rank)) :
    OpKernel [.value s, .value t] [.value (s.contract t dims batchDims)] :=
  ofProducts (primitiveContract "contract" (full "TorchLeanTest.CUDA.Layout")
      "Contractions run as one batched product of the operands with their axes moved."
      "Both pullbacks are batched products of the cotangent with the other operand."
      .torchLeanTape .implementationDefined) fun reproducible _ (a, b, ()) => do
    let batchX := batchDims.map (·.1.val)
    let batchY := batchDims.map (·.2.val)
    let innerX := dims.map (·.1.val)
    let innerY := dims.map (·.2.val)
    let freeX := (List.range s.rank).filter (· ∉ batchX ++ innerX)
    let freeY := (List.range t.rank).filter (· ∉ batchY ++ innerY)
    let extents (u : Shape) (axes : List Nat) : Shape := axes.map (u.getD · 0)
    -- Output axis `j` of a moved operand is its axis `order[j]` (`Broadcast.axisMap`'s encoding).
    let place (order : List Nat) : Array Nat := (order.map (· + 1)).toArray
    let orderX := batchX ++ freeX ++ innerX
    let orderY := batchY ++ innerY ++ freeY
    let movedX : Shape := extents s orderX
    let movedY : Shape := extents t orderY
    let batch := size (extents s batchX)
    let rows := size (extents s freeX)
    let inner := size (extents s innerX)
    let columns := size (extents t freeY)
    let x ← Recording.append (moveNode s movedX (place orderX) · "permute" a)
    let y ← Recording.append (moveNode t movedY (place orderY) · "permute" b)
    let x ← Recording.append (reshapeNode movedX [batch, rows, inner] · "reshape" x)
    let y ← Recording.append (reshapeNode movedY [batch, inner, columns] · "reshape" y)
    let product ← Recording.append
      (bmm reproducible batch rows inner columns none false false id id · x y)
    Recording.append
      (reshapeNode [batch, rows, columns] (s.contract t dims batchDims) · "reshape" product)

end OpKernel
end LibTorch
end TorchLean
