/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness.CUDA

/-!
# Gradients only for the parents that need one

Every CUDA node is built by `LibTorch.Tape.node`, whose backward runs its pullback with the flags of
its parents, so a node computes no contribution for a parent that requires no gradient: an input or
a target leaf, or a frozen weight. These checks record entries of `LibTorch.OpKernel.ofOp` with two
or more parents on leaves of small binary32 values, once with every leaf requiring a gradient and
once with each leaf frozen in turn (`requiresGrad := false`). For every node the recording appends
(an entry such as the matrix product appends reshapes around its product), with a cotangent of
ones:

* the node's contributions go exactly to its parents that require a gradient;
* each has the bytes of the contribution to the same parent when every leaf requires one;
* its backward makes no more native calls than with every leaf flagged, and fewer at the positions
  listed for the entry, whose contribution has native work of its own
  (`LibTorch.nativeCounter .calls`). Where one native call returns several gradients (the
  convolution, cross-entropy, the extrema), freezing a parent removes work inside that call, which
  the call count does not see; the first two checks cover those.

A tape that computed every contribution and had the reverse sweeps drop those of frozen parents
would fail the first and third checks.

The architecture check is a LoRA adapter (Hu et al. 2021) on a frozen linear layer: the base weight
and bias, the input and the regression target are frozen leaves and the two factors are trained,
`y = W x + b + s (x Aᵀ) Bᵀ`. On its tape no node sends a contribution to a frozen parent, the
factors' gradients from `LibTorch.Tape.backwardSparse` have the bytes of those with every leaf
trainable, and the sweep makes fewer native calls. These are runtime checks of the exercised
entries and shapes.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Frozen
open TorchLean

/-- An entry recorded on leaves: its label, the shapes and values of its parents, the recording on
a tape whose leaves `0, …, n - 1` are the parents, and the positions whose freezing must save native
calls. -/
structure Case where
  /-- The label in messages. -/
  label : String
  /-- The shape and the values of each parent leaf. -/
  leaves : Array (Shape × Array Float)
  /-- Record the entry on a tape whose first nodes are the leaves, by their ids. -/
  record : Tape LibTorch.SomeBuffer → Array Nat → IO (Tape LibTorch.SomeBuffer × Nat)
  /-- The parent positions whose freezing makes the backward cheaper in native calls. -/
  cheaper : List Nat := []

/-- One node's backward: whether each parent position requires a gradient, and the contributions
the node sent, by position, with their host values. -/
structure Sent where
  /-- Whether the parent at each position requires a gradient. -/
  needs : Array Bool
  /-- The contributions, by parent position. -/
  values : Array (Nat × FloatArray)

/-- Small binary32 values `((i * 7 + phase) mod 11 - 5) / 4`, none of them large. -/
def pattern (n phase : Nat) : Array Float :=
  Array.ofFn fun i : Fin n => (Float.ofNat ((i.val * 7 + phase) % 11) - 5) / 4

/-- A buffer of ones of shape `s`. -/
def ones (s : Shape) : IO LibTorch.SomeBuffer := do
  let buffer ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk (Array.replicate (Shape.size s) 1.0))
  pure { shape := s, buffer }

/-- The backward of `node` on a cotangent of ones: its contributions with their host values, and
the native calls it made. -/
def backwardOf (t : Tape LibTorch.SomeBuffer) (node : Tape.Node LibTorch.SomeBuffer) :
    IO (Sent × Nat) := do
  let seed ← ones node.value.shape
  let before ← LibTorch.nativeCounter .calls
  let sent ← IO.ofExcept (← IO.lazyPure fun _ => node.backward seed)
  let calls := (← LibTorch.nativeCounter .calls) - before
  let mut values := #[]
  for (k, g) in sent do
    values := values.push (k, ← LibTorch.Buffer.toFloatArrayIO g.buffer)
  pure ({ needs := node.parents.map (LibTorch.Tape.needsGrad t), values }, calls)

/-- Record `c` on leaves frozen where `frozen k` holds, then run the backward of every node the
recording appended: what each sent, and the native calls of all of them. -/
def contributions (c : Case) (frozen : Nat → Bool) : IO (Array Sent × Nat) := do
  let mut t : Tape LibTorch.SomeBuffer := .empty
  let mut ids : Array Nat := #[]
  for k in [0:c.leaves.size] do
    let (s, values) := c.leaves[k]!
    let buffer ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk values)
    let (t', id) := TorchLean.Tape.leaf t { shape := s, buffer } (requiresGrad := !frozen k)
    t := t'
    ids := ids.push id
  let (tape, _) ← c.record t ids
  let mut out := #[]
  let mut calls := 0
  for id in [c.leaves.size:tape.size] do
    let some node := tape.getNode? id | throw <| IO.userError s!"{c.label}: no node {id}"
    let (sent, n) ← backwardOf tape node
    out := out.push sent
    calls := calls + n
  pure (out, calls)

/-- The bytes of a host array. -/
def bits (x : FloatArray) : Array UInt64 := x.toList.toArray.map Float.toBits

/-- The checks of the module doc for `c`: each leaf frozen in turn against every leaf flagged. -/
def check (c : Case) : IO Unit := do
  let (all, allCalls) ← contributions c fun _ => false
  for k in [0:c.leaves.size] do
    let (part, calls) ← contributions c (· == k)
    for (sent, full) in part.zip all do
      for (position, _) in sent.values do
        unless sent.needs[position]?.getD false do
          throw <| IO.userError s!"{c.label}, leaf {k} frozen: a node sends a contribution to \
            position {position}, whose parent needs no gradient"
      for (position, expected) in full.values do
        if sent.needs[position]?.getD false then
          let some (_, value) := sent.values.find? (·.1 == position)
            | throw <| IO.userError
                s!"{c.label}, leaf {k} frozen: no contribution to position {position}"
          unless bits value == bits expected do
            throw <| IO.userError
              s!"{c.label}, leaf {k} frozen: the contribution to position {position} is \
                {value}, with every leaf flagged {expected}"
    unless calls ≤ allCalls do
      throw <| IO.userError
        s!"{c.label}, leaf {k} frozen: {calls} native calls, {allCalls} with every leaf flagged"
    if c.cheaper.contains k && !(calls < allCalls) then
      throw <| IO.userError
        s!"{c.label}, leaf {k} frozen: still {calls} native calls, as with every leaf flagged"
  IO.println s!"frozen parents ({c.label}): no contribution to a frozen parent: ok"

/-- Record `op` through its CUDA entry. -/
def entry {ins : List Port} {s : Shape} (name : String) (op : Op ins [.value s])
    (args : Array Nat → Tape.Args (Tensor Float ·) ins)
    (t : Tape LibTorch.SomeBuffer) (ids : Array Nat) : IO (Tape LibTorch.SomeBuffer × Nat) :=
  Harness.CUDA.record t name op (args ids)

/-- The matrix product of an `m × n` and an `n × p` matrix. -/
def product (m n p : Nat) : Op [.value [m, n], .value [n, p]] [.value [m, p]] :=
  Op.matmul (batchA := []) (batchB := []) (batch := []) (m := m) (n := n) (p := p)
    false false (fun h => nomatch h) (fun h => nomatch h) (Shape.CanBroadcastTo.refl [])
    (Shape.CanBroadcastTo.refl [])

/-- The grouped convolution of `TorchLeanTest.CUDA.Graph.checkConvPullback` (two groups, stride
two, padding one before and dilation two, on a batch of two) recorded on the kernel, the bias and
the input. -/
def convolution (t : Tape LibTorch.SomeBuffer) (ids : Array Nat) :
    IO (Tape LibTorch.SomeBuffer × Nat) := do
  let dims : Shape.ConvDims [2, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  Harness.CUDA.record t "conv"
    (.conv dims (fun _ => 2) (fun _ => 1) (fun _ => 0) (fun _ => 2) 2 (Shape.size_vector _).symm
      (Shape.expandAxis_extent _ _).symm (Shape.conv_eq_expandAxis_batch _ _ _ _ _ _) (by decide))
    (ids[0]!, ids[1]!, ids[2]!, ())

/-- Two parents of shape `[4]`. -/
def two (name : String) (op : Op [.value [4], .value [4]] [.value [4]]) (cheaper : List Nat) :
    Case :=
  { label := name, leaves := #[([4], pattern 4 1), ([4], pattern 4 2)], cheaper
    record := entry name op fun ids => (ids[0]!, ids[1]!, ()) }

/-- The entries checked, each on small values. -/
def cases : List Case :=
  let v := fun (s : Shape) (phase : Nat) => (s, pattern (Shape.size s) phase)
  [ two "add" (.add (s := [4])) []
  , two "sub" (.sub (s := [4])) [0, 1]
  , two "mul" (.mul (s := [4])) [0, 1]
  , two "div" (.div (s := [4]) .none) [0, 1]
  , two "max" (.maximum (s := [4])) []
  , two "min" (.minimum (s := [4])) []
  , two "binary_cross_entropy_with_logits" (.binaryCrossEntropyWithLogits (s := [4])) [0, 1]
  , { label := "mul_div", leaves := #[v [4] 1, v [4] 2, ([4], #[1.5, -2, 3, 0.5])]
      cheaper := [0, 1, 2]
      record := entry "mul_div" (.mulDiv (s := [4])) fun ids => (ids[0]!, ids[1]!, ids[2]!, ()) }
  , { label := "select", leaves := #[v [4] 1, v [4] 2], cheaper := [0, 1]
      record := entry "select" (.select (s := [4]))
        fun ids => (.data (Tensor.ofFlatFn fun i => i.val % 2 == 0), ids[0]!, ids[1]!, ()) }
  , { label := "mse_loss", leaves := #[v [4] 1, v [4] 2], cheaper := [1]
      record := entry "mse_loss" (.mseLoss (s := [4]) .mean) fun ids => (ids[0]!, ids[1]!, ()) }
  , { label := "cross_entropy", leaves := #[v [2, 3] 1, v [2, 3] 2]
      record := entry "cross_entropy"
        (show Op [.value [2, 3], .value [2, 3]] [.value .scalar] from
          Op.crossEntropy (s := [2, 3]) ⟨1, by decide⟩ .mean .logits)
        fun ids => (ids[0]!, ids[1]!, ()) }
  , { label := "linear", leaves := #[v [2, 3] 1, v [2] 2, v [2, 3] 3], cheaper := [0, 1, 2]
      record := entry "linear" (.linear (lead := [2]) (inDim := 3) (outDim := 2))
        fun ids => (ids[0]!, ids[1]!, ids[2]!, ()) }
  , { label := "matmul", leaves := #[v [3, 4] 1, v [4, 3] 2], cheaper := [0, 1]
      record := entry "matmul" (product 3 4 3) fun ids => (ids[0]!, ids[1]!, ()) }
  , { label := "cat", leaves := #[v [2, 3] 1, v [1, 3] 2], cheaper := [0, 1]
      record := entry "cat" (.cat (s := [2, 3]) ⟨0, by decide⟩ [2, 1])
        fun ids => (ids[0]!, ids[1]!, ()) }
  , { label := "conv", leaves := #[v [2, 2, 2] 1, v [2] 2, v [2, 4, 5] 3]
      record := convolution }
  , { label := "layer_norm", leaves := #[v [2, 12] 1, v [12] 2, v [12] 3]
      record := entry "layer_norm"
        (.layerNorm (lead := [2]) (normalized := [12]) (x := [2, 12])
          (Shape.size_vector _).symm (Shape.size_vector _).symm rfl)
        fun ids => (ids[0]!, ids[1]!, ids[2]!, .data (Tensor.scalar (1 / 64 : Float)), ()) }
  , { label := "multihead_attention"
      leaves := #[v [4, 4] 1, v [4, 4] 2, v [4, 4] 3, v [4, 4] 4, v [3, 4] 5]
      cheaper := [0, 1, 2, 3, 4]
      record := entry "multihead_attention"
        (Op.multiheadAttention (batch := []) (n := 3) (numHeads := 2) (dModel := 4) (headDim := 2)
          (by decide) .unmasked)
        fun ids => (ids[0]!, ids[1]!, ids[2]!, ids[3]!, ids[4]!, ()) } ]

/-! ## A LoRA adapter on a frozen linear layer -/

/-- The tape of `mse (W x + b + s (x Aᵀ) Bᵀ, y)` for a batch of 2 rows of width 4, a layer of width
3 and rank 2, with the factors stored transposed (`Aᵀ : [4, 2]`, `Bᵀ : [2, 3]`) and trained, and
`W`, `b`, `x` and `y` trained only when `baseTrainable`: the tape, the ids of the two factors and
the loss. -/
def lora (baseTrainable : Bool) : IO (Tape LibTorch.SomeBuffer × Nat × Nat × Nat) := do
  let leaf := fun (t : Tape LibTorch.SomeBuffer) (s : Shape) (phase : Nat) (trainable : Bool) => do
    let buffer ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk (pattern (Shape.size s) phase))
    pure (TorchLean.Tape.leaf t { shape := s, buffer } (requiresGrad := trainable))
  let (t, w) ← leaf .empty [3, 4] 1 baseTrainable
  let (t, b) ← leaf t [3] 2 baseTrainable
  let (t, x) ← leaf t [2, 4] 3 baseTrainable
  let (t, y) ← leaf t [2, 3] 4 baseTrainable
  let (t, aT) ← leaf t [4, 2] 5 true
  let (t, bT) ← leaf t [2, 3] 6 true
  let (t, base) ← Harness.CUDA.record t "base" (.linear (lead := [2]) (inDim := 4) (outDim := 3))
    (w, b, x, ())
  let (t, down) ← Harness.CUDA.record t "x A^T" (product 2 4 2) (x, aT, ())
  let (t, up) ← Harness.CUDA.record t "(x A^T) B^T" (product 2 2 3) (down, bT, ())
  let (t, scaled) ← Harness.CUDA.record t "scale" (.scale (s := [2, 3]))
    (up, .data (Tensor.scalar 0.5), ())
  let (t, out) ← Harness.CUDA.record t "add" (.add (s := [2, 3])) (base, scaled, ())
  let (t, loss) ← Harness.CUDA.record t "mse" (.mseLoss (s := [2, 3]) .mean) (out, y, ())
  pure (t, aT, bT, loss)

/-- The factors' gradients of one sparse sweep of `lora`'s tape from its loss, and the native
calls of the sweep. -/
def loraSweep (t : Tape LibTorch.SomeBuffer) (aT bT loss : Nat) :
    IO ((FloatArray × FloatArray) × Nat) := do
  let seed ← ones .scalar
  let before ← LibTorch.nativeCounter .calls
  let grads ← LibTorch.Tape.backwardSparse t loss seed fun id => id == aT || id == bT
  let calls := (← LibTorch.nativeCounter .calls) - before
  let read := fun (id : Nat) => do
    let some g := grads.get? id | throw <| IO.userError s!"LoRA: no gradient of node {id}"
    LibTorch.Buffer.toFloatArrayIO g.buffer
  let out := (← read aT, ← read bT)
  LibTorch.Tape.releaseSparseGrads grads
  pure (out, calls)

/-- The LoRA checks of the module doc. -/
def checkLoRA : IO Unit := do
  let (frozen, aT, bT, loss) ← lora false
  for id in [0:frozen.size] do
    let some node := frozen.getNode? id | throw <| IO.userError s!"LoRA: no node {id}"
    if node.parents.isEmpty then continue
    let (sent, _) ← backwardOf frozen node
    for (position, _) in sent.values do
      unless sent.needs[position]?.getD false do
        throw <| IO.userError
          s!"LoRA: {node.label} sends a contribution to a parent that needs no gradient"
  let ((dA, dB), frozenCalls) ← loraSweep frozen aT bT loss
  let (full, aT', bT', loss') ← lora true
  let ((dA', dB'), fullCalls) ← loraSweep full aT' bT' loss'
  unless bits dA == bits dA' && bits dB == bits dB' do
    throw <| IO.userError "LoRA: the factors' gradients depend on whether the base is trained"
  unless frozenCalls < fullCalls do
    throw <| IO.userError
      s!"LoRA: {frozenCalls} native calls with the base frozen, {fullCalls} with it trained"
  IO.println s!"frozen parents (LoRA adapter): factor gradients unchanged, {frozenCalls} native \
    calls against {fullCalls} with the base trained: ok"

/-- Every check of the module. -/
def run : IO Unit := do
  for c in cases do
    check c
  checkLoRA

end TorchLeanTest.CUDA.Frozen
