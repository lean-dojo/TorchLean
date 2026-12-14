/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Apply
public import TorchLean.NN.Session.Optimizer
public import TorchLeanTest.Harness.CUDA

/-!
# Boolean outputs on the tape

A comparison's Boolean output is a node of the session's tape (issue #57): on the CPU tape a
data node (`Tape.Value.data`), on the CUDA tape a Boolean buffer of `1` and `0`, both without a
gradient and with the operand nodes as parents, and the operators that read a mask take it there
and list it among their parents. The checks run on a CPU and on a CUDA session:

- `checkTape`: `gt` of a recorded tensor returns a reference to a new node holding its mask, which
  needs no gradient, has the recorded operand as its parent and reads back as the mask
  (`Session.getData`); reading a value node at a Boolean port is an error on both tapes.
- `checkEdges`: `select` of a recorded mask lists the mask after its two branches, and the mask of
  `ge` of two recorded tensors lists both.
- `checkAttentionMask`: scaled dot-product attention, attention after the score product and
  multi-head attention read a recorded mask at their Boolean input, with the bits of the same mask
  as host data; on CUDA nothing moves between host and device for it.
- `checkMovements`: a recorded mask reshaped, sliced and concatenated at Boolean elements stays a
  Boolean node; on CUDA nothing is downloaded or uploaded (native counters), and the bits are the
  CPU session's.
- `checkConsumers`: `select`, `cast .bool` and `maskedSoftmax` read that node, with the values of
  the same mask passed as host data; on CUDA they upload nothing for it (the native upload
  counter), where the host mask is uploaded at each call.
- `checkModels`: two architectures with a computed mask, a ReLU network whose mask is `h > 0`
  (selection) and an attention block whose causal mask is the comparison `row ≥ column` of two
  position tensors (masked softmax). Their losses and gradients are PyTorch 2.13's in binary64
  within `1e-12` relative, on both sessions (`pytorchRelu`, `pytorchCausal`, computed once by the
  PyTorch programs in their docstrings from the same entries), and on CUDA the comparison and the
  masked softmax upload nothing.

These are runtime checks of the exercised operators, shapes and two models.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.TapeData
open TorchLean
open TorchLeanTest.Harness (expect)

/-- The entry of every test tensor: `(((k * 37 + 11) mod 23) - 11) / 8` at row-major position `k`
after `offset`, exact in binary64. -/
def entry (offset k : Nat) : Float :=
  (Float.ofNat (((offset + k) * 37 + 11) % 23) - 11.0) / 8.0

/-- The test tensor of shape `s` at `offset`. -/
def tensorAt (s : Shape) (offset : Nat) : Tensor Float s :=
  Tensor.ofFlatFn fun i => entry offset i.val

/-- The entries of a tensor. -/
def entries {β : Type} [Storage β] {s : Shape} (x : Tensor β s) : Array β := x.toArray

/-- The node a data output names, or a failure for host data. -/
def nodeOf {β : Type} [Storage β] {s : Shape} (label : String) :
    Port.FrozenArg (TensorRef β) (Tensor β ·) s → IO (TensorRef β s)
  | .ref r => pure r
  | .data _ => throw <| IO.userError s!"{label}: the output is host data, not a node of the tape"

/-- The shape of the masks of `checkTape` and `checkConsumers`. -/
abbrev s : Shape := [2, 4]

/-- `gt x 0` of a recorded `x` is a node holding its mask, without parents or gradient. -/
def checkTape (session : Session Float) : IO Unit := do
  session.resetTape
  let x := tensorAt s 0
  let xRef ← session.input x (requiresGrad := true)
  let size := (← session.tape.get).size
  let (mask, ()) ← session.apply "gt" (Op.gt (s := s)) (.ref xRef, .data (Tensor.full s 0.0), ())
  let mask ← nodeOf "gt" mask
  expect "gt: the mask is not the next node" (mask.id == size)
  let read ← session.getData (.bool s) mask.id mask.identity?
  expect "gt: the node does not read back as the mask"
    (entries read == (entries x).map fun v => decide (v > 0.0))
  match ← session.tape.get with
  | .cpu tape =>
    let some node := tape.getNode? mask.id | throw <| IO.userError "gt: no CPU node"
    expect s!"gt: the CPU node needs a gradient or its parents are {node.parents}"
      (!node.requiresGrad && node.parents == #[xRef.id])
    match node.value with
    | .data p _ => expect "gt: the CPU node is data of another port" (p == .bool s)
    | .tensor _ => throw <| IO.userError "gt: the CPU node holds a tensor"
  | .cuda tape =>
    let some node := tape.getNode? mask.id | throw <| IO.userError "gt: no CUDA node"
    expect s!"gt: the CUDA node needs a gradient or its parents are {node.parents}"
      (!node.requiresGrad && node.parents == #[xRef.id] && node.value.shape == s &&
        node.value.bool)
  let value : TensorRef Bool s := { id := xRef.id, identity? := xRef.identity? }
  let read ← try
      discard <| session.getData (.bool s) value.id value.identity?
      pure true
    catch _ => pure false
  expect "getData: a value node read at a Boolean port" (!read)
  let selected ← try
      discard <| session.apply "select" (Op.select (s := s)) (.ref value, xRef, xRef, ())
      pure true
    catch _ => pure false
  expect "select: a value node read as its mask" (!selected)

/-- The parents of the nodes: the mask of `ge` of two recorded tensors lists both, and `select`
lists its branches, then the mask. -/
def checkEdges (session : Session Float) : IO Unit := do
  session.resetTape
  let xRef ← session.input (tensorAt s 30)
  let yRef ← session.input (tensorAt s 40)
  let (mask, ()) ← session.apply "ge" (Op.ge (s := s)) (.ref xRef, .ref yRef, ())
  let maskRef ← nodeOf "ge" mask
  let (selected, ()) ← session.apply "select" (Op.select (s := s)) (mask, xRef, yRef, ())
  let parents (id : Nat) : IO (Array Nat) := do
    match ← session.tape.get with
    | .cpu tape => pure ((tape.getNode? id).map (·.parents) |>.getD #[])
    | .cuda tape => pure ((tape.getNode? id).map (·.parents) |>.getD #[])
  let pm ← parents maskRef.id
  expect s!"ge: the mask's parents are {pm}" (pm == #[xRef.id, yRef.id])
  let ps ← parents selected.id
  expect s!"select: the parents are {ps}" (ps == #[xRef.id, yRef.id, maskRef.id])

/-- The shape of the masks of `checkMovements`. -/
abbrev m : Shape := [4, 6]

/-- A mask recorded by `lt`, reshaped to `[6, 4]`, its rows `1` to `3` sliced, and the reshaped
mask concatenated with itself, all at Boolean elements: each output is a Boolean node; on CUDA
nothing moves between host and device; the bits of the slice and the concatenation, read back, are
returned for `run`'s comparison with the CPU session and checked against the mask computed on the
host. -/
def checkMovements (session : Session Float) : IO (Array Bool) := do
  session.resetTape
  let a := tensorAt m 50
  let b := tensorAt m 60
  let aRef ← session.input a
  let bRef ← session.input b
  let (mask, ()) ← session.apply "lt" (Op.lt (s := m)) (.ref aRef, .ref bRef, ())
  let ((sl, c), down, up) ← Harness.CUDA.traffic do
    let (r, ()) ← session.apply "reshape" (Op.reshape (s := m) (t := [6, 4]) (by decide) .bool)
      (mask, ())
    let (sl, ()) ← session.apply "slice"
      (Op.slice (s := [6, 4]) [⟨0, Nat.zero_lt_two⟩] [1] [4] [1] (by decide) .bool) (r, ())
    let (c, ()) ← session.apply "cat" (Op.cat (s := [6, 4]) ⟨0, Nat.zero_lt_two⟩ [6, 6] .bool)
      (r, r, ())
    pure (sl, c)
  let sl ← nodeOf "slice" sl
  let c ← nodeOf "cat" c
  if session.options.isCUDA then
    expect s!"Boolean movements moved {down} bytes down and {up} up" (down == 0 && up == 0)
    match ← session.tape.get with
    | .cuda tape =>
      for id in [sl.id, c.id] do
        let some node := tape.getNode? id | throw <| IO.userError "no CUDA node of a movement"
        expect "a movement's CUDA node is not Boolean data" (node.value.bool && !node.requiresGrad)
    | .cpu _ => throw <| IO.userError "a CUDA session with a CPU tape"
  let sliced := entries (← session.getData (.bool [3, 4]) sl.id sl.identity?)
  let joined := entries (← session.getData (.bool [12, 4]) c.id c.identity?)
  let lt := ((entries a).zip (entries b)).map fun (x, y) => decide (x < y)
  expect "Boolean slice: not rows 1 to 3 of the reshaped mask" (sliced == lt.extract 4 16)
  expect "Boolean concatenation: not the reshaped mask twice" (joined == lt ++ lt)
  pure (sliced ++ joined)

/-- `select`, `cast .bool` and `maskedSoftmax` read a mask recorded by `ge`, with the values they
give for the same mask as host data, and on CUDA they upload nothing for it. The values on the two
sessions are compared by `run`. -/
def checkConsumers (session : Session Float) : IO (Array Float) := do
  session.resetTape
  let x := tensorAt s 10
  let y := tensorAt s 20
  let xRef ← session.input x
  let yRef ← session.input y
  let (mask, ()) ← session.apply "ge" (Op.ge (s := s)) (.ref xRef, .ref yRef, ())
  let node ← nodeOf "ge" mask
  let host ← session.getData (.bool s) node.id node.identity?
  let ((selected, cast, soft), sent) ← Harness.CUDA.uploadedBy do
    let (selected, ()) ← session.apply "select" (Op.select (s := s)) (mask, xRef, yRef, ())
    let (cast, ()) ← session.apply "cast" (Op.cast (s := s) .bool) (mask, ())
    let (soft, ()) ← session.apply "masked_softmax" (Op.maskedSoftmax (s := s) ⟨1, by decide⟩)
      (xRef, mask, ())
    pure (selected, cast, soft)
  let ((selected', cast', soft'), sentHost) ← Harness.CUDA.uploadedBy do
    let (selected, ()) ← session.apply "select" (Op.select (s := s)) (.data host, xRef, yRef, ())
    let (cast, ()) ← session.apply "cast" (Op.cast (s := s) .bool) (.data host, ())
    let (soft, ()) ← session.apply "masked_softmax" (Op.maskedSoftmax (s := s) ⟨1, by decide⟩)
      (xRef, .data host, ())
    pure (selected, cast, soft)
  let bits (r : TensorRef Float s) : IO (Array UInt64) := do
    pure ((entries (← session.getValue r)).map Float.toBits)
  expect "select: the recorded mask and the host mask differ"
    ((← bits selected) == (← bits selected'))
  expect "cast: the recorded mask and the host mask differ" ((← bits cast) == (← bits cast'))
  expect "masked softmax: the recorded mask and the host mask differ"
    ((← bits soft) == (← bits soft'))
  expect "cast: not 1 where x ≥ y and 0 elsewhere" ((entries (← session.getValue cast)) ==
    ((entries x).zip (entries y)).map fun (a, b) => if a ≥ b then 1.0 else 0.0)
  if session.options.isCUDA then
    expect s!"the recorded mask was uploaded ({sent} bytes)" (sent == 0)
    expect "the host mask was not uploaded" (sentHost > 0)
  pure ((entries (← session.getValue selected)) ++ (entries (← session.getValue soft)))

/-- The attention operators with a mask recorded by `ge` of two position tensors, `row ≥ column`,
at their Boolean input: scaled dot-product attention, attention after the score product and
multi-head attention, each also with the same mask as host data. The outputs and the gradients of
the query, key and value (of the scores and value, of the input and projections) have the same bits
with either mask; on CUDA the calls with the recorded mask move no byte between host and device
(native counters); every output node lists the mask's node among its parents. The values are
returned for `run`'s comparison with the CPU session. -/
def checkAttentionMask (session : Session Float) : IO (Array Float) := do
  let n := 4
  let rows := Tensor.ofFlatFn (s := [n, n]) fun i => Float.ofNat (i.val / n)
  let cols := Tensor.ofFlatFn (s := [n, n]) fun i => Float.ofNat (i.val % n)
  let host : Tensor Bool [n, n] :=
    Tensor.ofFlatFn fun i => decide (i.val / n ≥ i.val % n)
  let run (recorded : Bool) : IO (Array Float × Nat × Nat × Bool) := do
    session.resetTape
    let q ← session.input (tensorAt [n, 2] 70) (requiresGrad := true)
    let k ← session.input (tensorAt [n, 2] 80) (requiresGrad := true)
    let v ← session.input (tensorAt [n, 2] 90) (requiresGrad := true)
    let s ← session.input (tensorAt [n, n] 100) (requiresGrad := true)
    let w ← session.input (Tensor.full [n, n] 1.0)
    let wq ← session.input (tensorAt [2, 2] 110) (requiresGrad := true)
    let wk ← session.input (tensorAt [2, 2] 120) (requiresGrad := true)
    let wv ← session.input (tensorAt [2, 2] 130) (requiresGrad := true)
    let wo ← session.input (tensorAt [2, 2] 140) (requiresGrad := true)
    let rowsRef ← session.input rows
    let colsRef ← session.input cols
    let mask ← if recorded then do
        let (mask, ()) ← session.apply "ge" (Op.ge (s := [n, n])) (.ref rowsRef, .ref colsRef, ())
        pure mask
      else pure (.data host)
    let ((a, b, c), down, up) ← Harness.CUDA.traffic do
      let (a, ()) ← session.apply "sdpa"
        (Op.scaledDotProductAttention (batch := []) (rows := n) (keys := n) (depth := 2)
          (width := 2) .masked .twoPass) (q, k, v, .data (Tensor.scalar 0.5), mask, ())
      let (b, ()) ← session.apply "attention_from_scores"
        (Op.attentionFromScores (batch := []) (rows := n) (keys := n) (width := 2) .masked)
        (s, v, w, mask, ())
      let (c, ()) ← session.apply "mha"
        (Op.multiheadAttention (batch := []) (n := n) (numHeads := 1) (dModel := 2)
          (headDim := 2) (by decide) .masked) (wq, wk, wv, wo, q, mask, ())
      pure (a, b, c)
    let edges ← match mask with
      | .data _ => pure true
      | .ref m => do
        let parents (id : Nat) : IO (Array Nat) := do
          match ← session.tape.get with
          | .cpu tape => pure ((tape.getNode? id).map (·.parents) |>.getD #[])
          | .cuda tape => pure ((tape.getNode? id).map (·.parents) |>.getD #[])
        pure ((← [a.id, b.id, c.id].allM fun id => do pure ((← parents id).contains m.id)))
    let ones := Tensor.full [n, 2] 1.0
    let ga ← session.backwardDenseAll a ones
    let gb ← session.backwardDenseAll b ones
    let gc ← session.backwardDenseAll c ones
    let mut values := (entries (← session.getValue a)) ++ (entries (← session.getValue b)) ++
      (entries (← session.getValue c))
    for g in [← Session.grad ga q, ← Session.grad ga k, ← Session.grad ga v, ← Session.grad gb v,
        ← Session.grad gc q] do
      values := values ++ entries g
    values := values ++ entries (← Session.grad gb s)
    for g in [← Session.grad gc wq, ← Session.grad gc wk, ← Session.grad gc wv,
        ← Session.grad gc wo] do
      values := values ++ entries g
    pure (values, down, up, edges)
  let (onTape, down, up, edges) ← run true
  let (onHost, _, upHost, _) ← run false
  expect "attention: a recorded mask and the same host mask give different bits"
    (onTape.map Float.toBits == onHost.map Float.toBits)
  expect "attention: an output does not list the recorded mask among its parents" edges
  if session.options.isCUDA then
    expect s!"attention with a recorded mask moved {down} bytes down and {up} up"
      (down == 0 && up == 0)
    IO.println s!"attention with the host mask uploaded {upHost} bytes"
  pure onTape

/-- PyTorch 2.13's float64 loss of the ReLU network (`pytorchRelu`). -/
def pytorchReluLoss : Array UInt64 := #[0x400E816A00000000]

/-- PyTorch's float64 gradients of the ReLU network, `W1`, `b1`, `W2`, `b2` row-major, from
`h = x @ W1.T + b1; y = torch.where(h > 0, h, 0) @ W2.T + b2; mse_loss(y, t).backward()`, every
tensor `entry` at the offset `reluOn` gives it. -/
def pytorchRelu : List (Array UInt64) := [
  #[0x3FECCB0000000000, 0xBFF47B0000000000, 0x3FBF0C0000000000, 0x3FEF3C2000000000,
    0x3FEF4EC000000000, 0xBFF0009000000000, 0x3FD9B60000000000, 0xBFE2350000000000,
    0x3FAC300000000000, 0x40066F6000000000, 0x3FE0510000000000, 0xBFFC8DC000000000,
    0x3FD9DB4000000000, 0xBF80580000000000, 0xBFCB1E0000000000],
  #[0xBFF3EE0000000000, 0x3FFC238000000000, 0xBFE1C00000000000, 0x4000510000000000,
    0x3FD7700000000000],
  #[0x3FF00C0000000000, 0x40085BE800000000, 0x3FF82C0000000000, 0x3FEC9C8000000000,
    0x3FD4F6C000000000, 0x3F73000000000000, 0x3FC25F0000000000, 0xBFA8200000000000,
    0x3FEE5B0000000000, 0x3FDC5E8000000000],
  #[0x4000380000000000, 0x3FEFE00000000000]]

/-- PyTorch's float64 loss of the attention block (`pytorchCausal`). -/
def pytorchCausalLoss : Array UInt64 := #[0x40071BCC4BE4B503]

/-- PyTorch's float64 gradients of the attention block, `Wq`, `bq`, `Wk`, `bk`, `Wv`, `x` row-major,
from `q = x @ Wq.T + bq; k = x @ Wk.T + bk; v = x @ Wv.T; s = (0.5 * q @ k.T).masked_fill(~(rows >=
cols), -inf); mse_loss(softmax(s, 1) @ v, t).backward()`, every tensor `entry` at the offset
`causalOn` gives it. -/
def pytorchCausal : List (Array UInt64) := [
  #[0xBF7F9887936143AE, 0x3F777E81D30EA6D5, 0x3F8E16754C81FB30, 0x3F992AA2E286ADF2,
    0xBF9DAFD6FCE72BDF, 0xBF7D317454C816C2, 0xBF90886263AF7F71, 0x3F91C7BBB8D56ACD,
    0x3F865797BB730346],
  #[0x3FA25AB06F477203, 0xBFA9F8CCC62D5C82, 0x3FA629BE9ABA6743],
  #[0xBF9B63C481017693, 0xBF7C317DED22A5A7, 0xBF9B63C481017689, 0xBFBB1240C0CF08A2,
    0xBFB163F81347F331, 0xBFBB1240C0CF089E, 0x3FB3B13673AA7087, 0x3FA71FBB768EC096,
    0x3FB3B13673AA7081],
  #[0x3C90000000000000, 0x3C99000000000000, 0xBC9EE00000000000],
  #[0xBFE6174AFCD512C2, 0x3FEC1A6A28ABF714, 0xBFF9099EAB565352, 0xBFA83044D2165152,
    0x3F8BAD84029D8918, 0xBFB46D77BE607DFD, 0x3FE1CD027F1EF7F4, 0xBFE403FA923D98DE,
    0x3FF3747A6C7B45EC],
  #[0x40011FE6BF667BFD, 0xBFF1BBB24D090A0F, 0x3FFBEFA6DF6E50CB, 0x3FCDD7B18F3A1C55,
    0xBFBDC4456E8E60D4, 0x3FE035EB76723A93, 0xBF9614C3FF99517A, 0x3FA0AF4123BD98C1,
    0x3F839CA494C4B904, 0xBF8A6C4B93F69DC1, 0x3FA7BB0828657D5E, 0xBF67075DDFD02164]]

/-- The ReLU network `W2 select (W1 x + b1 > 0) (W1 x + b1) 0 + b2` against a target, by mean
squared error: the loss and the gradients of the four parameters, and the upload bytes of the
comparison and the selection. -/
def reluOn (session : Session Float) : IO (Array Float × List (Array Float) × Nat) := do
  session.resetTape
  let x ← session.input (tensorAt [4, 3] 0)
  let w1 ← session.input (tensorAt [5, 3] 100) (requiresGrad := true)
  let b1 ← session.input (tensorAt [5] 200) (requiresGrad := true)
  let w2 ← session.input (tensorAt [2, 5] 300) (requiresGrad := true)
  let b2 ← session.input (tensorAt [2] 400) (requiresGrad := true)
  let target ← session.input (tensorAt [4, 2] 500)
  let zeros ← session.input (Tensor.full [4, 5] 0.0)
  let (h, ()) ← session.apply "linear" (Op.linear (lead := [4]) (inDim := 3) (outDim := 5))
    (w1, b1, x, ())
  let (a, sent) ← Harness.CUDA.uploadedBy do
    let (mask, ()) ← session.apply "gt" (Op.gt (s := [4, 5])) (.ref h, .ref zeros, ())
    let (a, ()) ← session.apply "select" (Op.select (s := [4, 5])) (mask, h, zeros, ())
    pure a
  let (y, ()) ← session.apply "linear" (Op.linear (lead := [4]) (inDim := 5) (outDim := 2))
    (w2, b2, a, ())
  let (loss, ()) ← session.apply "mse" (Op.mseLoss (s := [4, 2]) .mean) (y, target, ())
  let grads ← session.backwardDenseAll loss (Tensor.scalar 1)
  pure (entries (← session.getValue loss),
    [entries (← Session.grad grads w1), entries (← Session.grad grads b1),
      entries (← Session.grad grads w2), entries (← Session.grad grads b2)], sent)

/-- The attention block `softmax (0.5 q kᵀ, row ≥ column) v` of `q = x Wqᵀ + bq`, `k = x Wkᵀ + bk`
and `v = x Wvᵀ` against a target, by mean squared error, with the causal mask the comparison of two
position tensors: the loss, the gradients of `Wq`, `bq`, `Wk`, `bk`, `Wv` and `x`, and the upload
bytes of the comparison and the masked softmax. The products are `Op.linear` with zero biases. -/
def causalOn (session : Session Float) : IO (Array Float × List (Array Float) × Nat) := do
  session.resetTape
  let x ← session.input (tensorAt [4, 3] 600) (requiresGrad := true)
  let wq ← session.input (tensorAt [3, 3] 700) (requiresGrad := true)
  let bq ← session.input (tensorAt [3] 800) (requiresGrad := true)
  let wk ← session.input (tensorAt [3, 3] 900) (requiresGrad := true)
  let bk ← session.input (tensorAt [3] 1000) (requiresGrad := true)
  let wv ← session.input (tensorAt [3, 3] 1100) (requiresGrad := true)
  let target ← session.input (tensorAt [4, 3] 1200)
  let rows ← session.input (Tensor.ofFlatFn (s := [4, 4]) fun i => Float.ofNat (i.val / 4))
  let cols ← session.input (Tensor.ofFlatFn (s := [4, 4]) fun i => Float.ofNat (i.val % 4))
  let zeros4 ← session.input (Tensor.full [4] 0.0)
  let zeros3 ← session.input (Tensor.full [3] 0.0)
  let linear {o i : Nat} (w : TensorRef Float [o, i]) (b : TensorRef Float [o])
      (z : TensorRef Float [4, i]) : IO (TensorRef Float [4, o]) := do
    let (y, ()) ← session.apply "linear" (Op.linear (lead := [4]) (inDim := i) (outDim := o))
      (w, b, z, ())
    pure y
  let q ← linear wq bq x
  let k ← linear wk bk x
  let (vT, ()) ← session.apply "linear" (Op.linear (lead := [3]) (inDim := 3) (outDim := 4))
    (x, zeros4, wv, ())
  let scores ← linear k zeros4 q
  let (scaled, ()) ← session.apply "scale" (Op.scale (s := [4, 4]))
    (scores, .data (Tensor.scalar 0.5), ())
  let (p, sent) ← Harness.CUDA.uploadedBy do
    let (mask, ()) ← session.apply "ge" (Op.ge (s := [4, 4])) (.ref rows, .ref cols, ())
    let (p, ()) ← session.apply "masked_softmax"
      (Op.maskedSoftmax (s := [4, 4]) ⟨1, by decide⟩) (scaled, mask, ())
    pure p
  let out ← linear vT zeros3 p
  let (loss, ()) ← session.apply "mse" (Op.mseLoss (s := [4, 3]) .mean) (out, target, ())
  let grads ← session.backwardDenseAll loss (Tensor.scalar 1)
  pure (entries (← session.getValue loss),
    [entries (← Session.grad grads wq), entries (← Session.grad grads bq),
      entries (← Session.grad grads wk), entries (← Session.grad grads bk),
      entries (← Session.grad grads wv), entries (← Session.grad grads x)], sent)

/-- The entries of `got` with PyTorch's bits and the largest distance from PyTorch's `want`,
relative to `1 + |want|`, in units of `1e-16` rounded up; fail when an entry is farther than `1e-12`
or the lengths differ. -/
def againstPyTorch (label : String) (got : Array Float) (want : Array UInt64) :
    IO (Nat × Nat) := do
  expect s!"{label}: {got.size} entries, PyTorch has {want.size}" (got.size == want.size)
  let mut same := 0
  let mut worst := 0.0
  for (g, w) in got.zip want do
    if g.toBits == w then same := same + 1
    let w := Float.ofBits w
    let d := (g - w).abs / (1.0 + w.abs)
    expect s!"{label}: {g} where PyTorch's float64 value is {w}" (d ≤ 1e-12)
    worst := max worst d
  pure (same, (worst * 1e16).ceil.toUInt64.toNat)

/-- A model's loss and gradients against PyTorch's, and on CUDA no upload for the mask. -/
def checkModel (session : Session Float) (label : String)
    (model : Session Float → IO (Array Float × List (Array Float) × Nat))
    (loss : Array UInt64) (grads : List (Array UInt64)) : IO String := do
  let (l, g, sent) ← model session
  expect s!"{label}: {g.length} gradients, PyTorch has {grads.length}" (g.length == grads.length)
  let mut same := 0
  let mut total := 0
  let mut worst := 0
  for (got, want, k) in ((l, loss) :: g.zip grads).zipIdx.map fun ((a, b), k) => (a, b, k) do
    let (s, d) ← againstPyTorch s!"{label} entry group {k}" got want
    same := same + s
    total := total + got.size
    worst := max worst d
  if session.options.isCUDA then
    expect s!"{label}: the computed mask was uploaded ({sent} bytes)" (sent == 0)
  pure s!"{label}: {same} of {total} values with PyTorch's bits, at most {worst}e-16 relative"

/-- The two models on a session against PyTorch. -/
def checkModels (session : Session Float) : IO Unit := do
  let relu ← checkModel session "ReLU network" reluOn pytorchReluLoss pytorchRelu
  let causal ← checkModel session "causal attention" causalOn pytorchCausalLoss pytorchCausal
  IO.println s!"tape data on {session.options.device.cliName}: {relu}; {causal}: ok"

/-- Every check of this file on a session of `device`; on CUDA also against a CPU session. -/
def run (device : Backend.Device) : IO Unit := do
  let session ← Session.create (α := Float) { backend := .maintained device }
  checkTape session
  checkEdges session
  let moved ← checkMovements session
  let attended ← checkAttentionMask session
  let values ← checkConsumers session
  checkModels session
  if device == .cuda then
    let cpu ← Session.create (α := Float) { backend := .maintained .cpu }
    let cpuValues ← checkConsumers cpu
    expect "select and masked softmax on CUDA differ from the CPU"
      (values.map Float.toBits == cpuValues.map Float.toBits)
    expect "Boolean movements on CUDA differ from the CPU" (moved == (← checkMovements cpu))
    let attendedCpu ← checkAttentionMask cpu
    expect "attention with a recorded mask on CUDA differs from the CPU beyond 1e-12 relative"
      ((attended.zip attendedCpu).all fun (a, b) => (a - b).abs ≤ 1e-12 * (1.0 + b.abs))
  IO.println s!"Boolean outputs on the {device.cliName} tape, with their parents, moved at \
    Boolean elements and read by select, cast and masked softmax: ok"

end TorchLeanTest.CUDA.TapeData
