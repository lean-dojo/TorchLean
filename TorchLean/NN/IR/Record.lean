/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.OpGraph
public import TorchLean.NN.IR.OpContracts
public import TorchLean.NN.Batch
public import TorchLean.NN.Program -- shake: keep
public import TorchLean.NN.StateRole
public import TorchLean.Tensor.Movement.Positions
public import TorchLean.Tensor.Op.Codec

/-!
# Recording registered operators in the verifier IR

`record op args` appends the steps of one registered operator `op : TorchLean.Op` applied to `args`
to the typed graph of operators (`IR.OpGraph`) under construction, whose input is value `0`, and
returns its value output, and `recordAll op args` appends `op` as one step of itself and returns
every output. A step is a registered operator on positions of the graph, and its outputs are the
positions after the last one: an output at an index, Boolean or integer port is data (`Data`) that
refers to its position, which a later operator reads there. The `Ops` instance of `RecordM`
implements `applyAll` on the arguments that `Args.ofPortArgs` converts (frozen data becomes its
reference, a frozen reference passes unchanged) as `record` for an operator whose only output is a
value and as `recordAll` otherwise, and it rejects `applyRandom`. Its pure map of data (`mapData`)
maps a constant tensor and rejects a recorded output, whose tensor the recorder does not know, where
the result is an operand. Each operand reference is resolved when it is read, before later operands
add nodes, and its value must be at a port that the operator's input accepts. The operator must be
admissible (`Op.Admissible`: its attribute check passes, and its rule checks no input value and
reads no optional capability). `record` never reads the capability record of the call site's
`Op.Supported` instance, and `RecordM.input` is value `0` however often it is called.

An operand is a reference (`Ref`): a value of the graph, a constant tensor that becomes a
constant each time it is read, or a slot of the model's state, which becomes a constant each time
it is read and is listed with its slot and trainability (`RecordState.reads`). `recordForward`
passes the model's parameters as slots, so an exporter can give the constants of one slot one
tensor, and the trainable ones gradients. A slot read through `scale` or `clamp` is written as a
filled constant, which reads no slot. A value, detached or frozen port takes a reference, so frozen
data is passed as `.const t`, and an index, Boolean or integer port takes data, a recorded output
at that port or a constant tensor, which becomes a constant at the port. Every operator with a rule
in the table (`Op.isRuleAdmissible`) that reads no optional capability is one step of itself on its
operands, in port order: such an operator has a rule at every scalar
(`Op.hasRuleEverywhere_of_isRuleAdmissible`). The exceptions are these.
- `scale` is a product with a constant tensor filled with the factor, which must be a constant.
- `clamp` to frozen bounds at both ends with `ties = .interior`, the default, is the maximum with
  the lower bound, then the minimum with the upper bound, each with the constant bound as its first
  operand. `Context.clamp` puts the value first, so when the value and a bound are both NaN the
  recorded graph carries the bound's NaN where `Context.clamp` carries the value's. A scalar
  context with differentiation metadata is rejected, because the graph cannot conditionally clear
  its tangents at the bounds. The other forms of `clamp` are one step of themselves.
- Selecting one coordinate (`indexAt`) is a length-one slice followed by a reshape that drops that
  dimension.
- `rfft` and `irfft` along the second axis of a rank-two operand whose extent is already the one
  the transform length `n` reads are the products with the constant dense bases
  `RealFFT.forwardMatrix n` and `RealFFT.inverseMatrix n` and the reshapes that `Fourier.denseRFFT`
  and `Fourier.denseIRFFT` record: `rfft` takes the rows `[b, n]` to the bins `[b, n / 2 + 1, 2]`,
  and `irfft` takes the bins `[b, n / 2 + 1, 2]`, flattened to `[b, (n / 2 + 1) * 2]`, back to the
  rows `[b, n]`. `nn.functional.rfft` and `nn.functional.irfft` always pass such an operand, so a
  recorded program has no Fourier step. An operand the transform trims or zero-pads, or one of
  another rank or axis, is one step of the operator itself.
- `linear`, `layerNorm` and `batchNormRunning` are themselves, but their weights, scale, bias,
  running statistics and epsilon must be constants, and they become constants after the activation
  is resolved.
- `attentionFromScores` is a softmax over the last dimension, a product with the weights and a
  matrix product with the values. The mask input, when there is one, hard-masks the softmax: a
  blocked entry has a zero numerator, with no finite sentinel. A constant mask is repeated over the
  leading axes into one constant, and a recorded Boolean output is broadcast there by a Boolean
  `broadcast` step.
- `scaledDotProductAttention` with the two-pass softmax is the exchange of the key's last two axes,
  the product with the query scaled by the scale operand, the softmax over the keys (hard-masked
  as above) and the product with the value. Where `QuotientArithmetic.supported` fails, the scale
  must be a constant, applied after the product. The online schedule is not supported.
- `multiheadAttention` without leading axes is the projections, the head split by a reshape and
  an exchange of the token and head axes, the scaled scores, the softmax and the output
  projection. Over leading axes whose first extent is positive, each sequence is recorded alone by
  `mapBatch` along each leading axis.
- `Op.conv` is itself at any leading shape with channels-first dimension numbers, unit dilation,
  symmetric padding and one group, and its kernel and bias must be constants.
- `Op.pool` is itself for max pooling and padded average pooling with the unit window along the
  first axis, and symmetric padding, unit dilation and floor mode.

Random operators are not supported: graph random nodes derive keys from node positions, while eager
and typed execution count random calls. Any other pooling is rejected with its own message, an
operator without a rule in the table (a custom operation, an integer true division, a Boolean
scatter other than a replacement) with `TorchLean→IR: <tag> is outside the verifier IR fragment`,
where `<tag>` is the operator's codec tag, and an operator whose attribute check fails, whose rule
checks its input values or reads an optional capability with its own message.

Values are graph positions, so every parameter constant has its own position: an input followed by
a `linear` is input `0`, weight `1`, bias `2` and the linear map `3`.
`TorchLean.IR.OpGraph.eval_toLoweredGraph` proves that the graph of registered operators of a typed
graph returns its typed values at the outputs, for every input. No theorem relates the recorded
graph to the source program.

References (informal):
- IBP: Gowal et al. (2018).
- CROWN / DeepPoly-style linear relaxations: Zhang et al. (2018).
- LiRPA unification viewpoint: Xu et al. (2020).
-/

public section

namespace TorchLean.IR

open TorchLean.Tensor

/-- A reference produced while recording a TorchLean program: a value of the graph, by its
position, a compile-time tensor constant that becomes a constant each time it is an operand, or the
tensor `t` of slot `slot` of the model's state, trainable or not, which becomes a constant each time
it is an operand. A position is checked against the current graph (bounds and port) when an
operation reads it, and nothing ties it to the recording that produced it. -/
inductive RecordM.Ref (α : Type) [Storage α] : Shape → Type where
  | node  {s : Shape} (id : Nat) : Ref α s
  | const {s : Shape} (t : Tensor α s) : Ref α s
  | state {s : Shape} (slot : Nat) (trainable : Bool) (t : Tensor α s) : Ref α s

/-- The data of an index, Boolean or integer port while recording: a reference, to a recorded data
output or to a constant tensor, or the rejection of a pure map of a recorded output
(`RecordM.mapData`), reported where the data is an operand. -/
abbrev RecordM.Data (β : Type) [Storage β] (s : Shape) : Type :=
  Except String (RecordM.Ref β s)

/-- A pure map of data: `f` on a constant tensor or the tensor of a slot, a constant that reads no
slot, and a rejection at a recorded output, whose tensor the recorder does not know. -/
def RecordM.mapData {β γ : Type} [Storage β] [Storage γ] {s₁ s₂ : Shape}
    (f : Tensor β s₁ → Tensor γ s₂) : RecordM.Data β s₁ → RecordM.Data γ s₂
  | .ok (.const t) | .ok (.state _ _ t) => .ok (.const (f t))
  | .ok (.node id) => .error s!"TorchLean→IR: a pure map of the data at node {id} is outside the \
      verifier IR fragment"
  | .error e => .error e

/-- The typed graph of operators recorded so far over an input of shape `σ`. The ports are kept
twice: as the snoc list that indexes the graph, and as an array (`portArray`, equal as a list) that
the recorder reads by position in constant time. The recorder's own updates extend the array in
place when the state holds its only reference; a program that keeps an earlier state or its array
makes the next extension copy it. -/
structure RecordState (α : Type) [Storage α] (σ : Shape) where
  /-- The ports of the graph's values, the input first. -/
  ports : SnocList Port
  /-- The graph, with each constant stored as its tensor. -/
  graph : OpGraph (Port.Carrier α) σ ports
  /-- The constants that read the model's state, each by its position. -/
  reads : Array StateRead
  /-- The ports of the graph's values, as an array. -/
  portArray : Array Port
  /-- The array lists the ports of `ports`. -/
  toList_portArray : portArray.toList = ports.toList

/-- The state holding only the graph input. -/
def RecordState.init {α : Type} [Storage α] {σ : Shape} : RecordState α σ :=
  { ports := [.value σ]ₛ, graph := .input, reads := #[], portArray := #[.value σ],
    toList_portArray := rfl }

/-- The recording monad of TorchLean-to-IR lowering, for programs with an input of shape `σ`. -/
abbrev RecordM (α : Type) [Storage α] (σ : Shape) : Type → Type :=
  StateT (RecordState α σ) (Except String)

namespace RecordM

variable {α : Type} [Storage α] {σ : Shape}

/-- Run a shared IR shape contract and surface its error. -/
private def requireContract {β : Type} (r : Except String β) : RecordM α σ Unit := do
  match r with
  | .ok _ => pure ()
  | .error msg => throw msg

/-- The arguments of the input ports `ins` at the positions `ids`, rejected unless each position
names a value at a port that its input port accepts. -/
private def args (ports : Array Port) :
    (ins : List Port) → List Nat → Except String (OpGraph.Args ports.toList ins)
  | [], [] => .ok ()
  | p :: ps, id :: ids => do
      if h : id < ports.size then
        if hp : p.isCompatibleWithSource ports[id] = true then
          pure (⟨⟨id, by simpa using h⟩, by simpa using hp⟩, ← args ports ps ids)
        else throw s!"TorchLean→IR: node {id} has port {repr ports[id]}, which the \
          input port {repr p} does not accept"
      else throw s!"TorchLean→IR: node {id} is not in the recorded graph"
  | _, _ => throw "TorchLean→IR: internal error (operand count)"

/-- Append operator `o` on the values at `ids`, after checking the ports of its operands and that
it is admissible, and return the position of its first output. The state is the function's
argument and is updated once, so the port array grows in place unless another reference to it is
kept. -/
private def append {ins outs : List Port} (o : Op ins outs) (spec : o.HasRuleEverywhere)
    (ids : List Nat) : RecordM α σ Nat := fun st => do
  let name := o.tag
  let a ← args st.portArray ins ids
  match hc : o.check with
  | .error e => throw e
  | .ok () =>
      if hv : o.isValueChecked = false then
        if hn : o.need = .none then
          let n := st.portArray.size
          pure (n, { st with
            ports := st.ports.append outs
            graph := st.graph.push (.op o (st.toList_portArray ▸ a) ⟨hc, hv, hn, spec⟩)
            portArray := st.portArray ++ outs.toArray
            toList_portArray := by simp [st.toList_portArray] })
        else throw s!"TorchLean→IR: {name} reads an optional capability of the scalar"
      else throw s!"TorchLean→IR: {name} checks its input values"

/-- `append`, for an operator whose first output must be a value of shape `s`: the reference to
that output. -/
private def push {ins outs : List Port} {s : Shape} (o : Op ins outs) (spec : o.HasRuleEverywhere)
    (ids : List Nat) : RecordM α σ (Ref α s) := do
  unless outs.head? = some (.value s) do
    throw s!"TorchLean→IR: {o.tag} has outputs {repr outs}, not a value \
      of shape {repr s} first"
  return .node (← append o spec ids)

/-- The outputs of a step whose first output is at position `base`: the `i`-th output is the
reference to position `base + i`, as a value or as data. -/
private def outputs (base : Nat) : (outs : List Port) → Port.Outs (Ref α) outs Data
  | [] => ()
  | ⟨.value, _⟩ :: outs => (.node base, outputs (base + 1) outs)
  | ⟨.frozen, _⟩ :: outs => ((), outputs (base + 1) outs)
  | ⟨.detached, _⟩ :: outs => ((), outputs (base + 1) outs)
  | ⟨.index _, _⟩ :: outs => (.ok (.node base), outputs (base + 1) outs)
  | ⟨.bool, _⟩ :: outs => (.ok (.node base), outputs (base + 1) outs)
  | ⟨.integer _ _, _⟩ :: outs => (.ok (.node base), outputs (base + 1) outs)

/-- `append`, returning every output (`outputs`). -/
private def pushAll {ins outs : List Port} (o : Op ins outs) (spec : o.HasRuleEverywhere)
    (ids : List Nat) : RecordM α σ (Port.Outs (Ref α) outs Data) :=
  return outputs (← append o spec ids) outs

/-- The position `id`, rejected unless the current graph has a value at port `p` there. -/
private def position (p : Port) (id : Nat) : RecordM α σ Nat := do
  let st ← get
  if h : id < st.portArray.size then
    if st.portArray[id] = p then pure id
    else throw s!"TorchLean→IR: node {id} has port {repr st.portArray[id]}, not {repr p}"
  else throw s!"TorchLean→IR: node {id} is not in the recorded graph"

/-- The position of a reference. A graph value is checked against the current graph (bounds and
port) and returned, and a constant tensor or a slot is appended to the graph as a constant, a slot
listed in `reads`. -/
def materialize {s : Shape} (r : Ref α s) : RecordM α σ Nat := do
  match r with
  | .node id => position (.value s) id
  | .const t => constant (.value s) t
  | .state slot trainable t => do
      let id ← constant (.value s) t
      modify fun st => { st with reads := st.reads.push ⟨id, slot, trainable⟩ }
      pure id
where
  /-- Append a constant at port `p` and return its position, updating the state once. -/
  constant (p : Port) (t : p.Carrier α) : RecordM α σ Nat := fun st =>
    let n := st.portArray.size
    .ok (n, { st with
      ports := st.ports.snoc p, graph := st.graph.const p t, portArray := st.portArray.push p
      toList_portArray := by rw [Array.toList_push, st.toList_portArray, SnocList.toList_snoc] })

/-- The position of data at the index, Boolean or integer port `p`, whose tensors `constant` reads
as that port's: a recorded output is checked against the current graph (bounds and port) and
returned, and a constant tensor (or the tensor of a slot) is appended to the graph as a constant at
`p`. -/
private def materializeData {β : Type} [Storage β] {s : Shape} (p : Port)
    (constant : Tensor β s → p.Carrier α) : Ref β s → RecordM α σ Nat
  | .node id => position p id
  | .const t | .state _ _ t => materialize.constant p (constant t)

/-- The graph input, value `0`. -/
def input : RecordM α σ (Ref α σ) :=
  pure (.node 0)

/-- The tensor of a constant reference or slot. A graph value is rejected. -/
private def getConst {s : Shape} (r : Ref α s) : RecordM α σ (Tensor α s) :=
  match r with
  | .const t | .state _ _ t => pure t
  | .node _ =>
      throw "TorchLean IR lowering: expected a compile-time constant tensor (got a graph node)"

/-- Operator `o` on the given operands, materialized in order. -/
def op {ins outs : List Port} {s : Shape} (o : Op ins outs) (spec : o.HasRuleEverywhere)
    (operands : List ((t : Shape) × Ref α t)) : RecordM α σ (Ref α s) := do
  let ids ← operands.mapM fun ⟨_, r⟩ => materialize r
  push o spec ids

variable [Context α]

/-- The matrix product over the leading shape `batch`, with the optional `scale` inside each
contraction where the scalar supports it (`QuotientArithmetic.supported`). Otherwise the scale
must be a constant, applied as a product with a filled constant after the contraction. -/
private def product {batch : Shape} {m n p : Nat} (a : Ref α (batch ++ [m, n]))
    (b : Ref α (batch ++ [n, p])) (scale : Option (Ref α [])) :
    RecordM α σ (Ref α (batch ++ [m, p])) :=
  let matmul : Op [.value (Shape.matmulLeft false batch m n),
      .value (Shape.matmulRight false batch n p)]
      [.value (Shape.matmulOut false false batch m p)] :=
    .matmul false false (fun h => nomatch h) (fun h => nomatch h)
      (Shape.CanBroadcastTo.refl batch) (Shape.CanBroadcastTo.refl batch)
  match scale with
  | none => op matmul (fun _ _ _ _ => rfl) [⟨_, a⟩, ⟨_, b⟩]
  | some c =>
      if (inferInstance : Numeric.QuotientArithmetic α).supported then
        op (.scaledMatmul (batchA := batch) (batchB := batch) (batch := batch) (m := m) (n := n)
            (p := p) false false (fun h => nomatch h) (fun h => nomatch h)
            (Shape.CanBroadcastTo.refl batch) (Shape.CanBroadcastTo.refl batch))
          (fun _ _ _ _ => rfl) [⟨_, a⟩, ⟨_, b⟩, ⟨_, c⟩]
      else do
        let c ← getConst c
        let y : Ref α (batch ++ [m, p]) ← op matmul (fun _ _ _ _ => rfl) [⟨_, a⟩, ⟨_, b⟩]
        op (Op.mul (s := batch ++ [m, p])) (fun _ _ _ _ => rfl)
          [⟨_, y⟩, ⟨_, .const (Tensor.full (batch ++ [m, p]) c.item)⟩]

/-- The reshape of a value of shape `s` to the shape `t` of the same size. -/
private def reshape {s : Shape} (t : Shape) (x : Ref α s) : RecordM α σ (Ref α t) :=
  if h : s.size = t.size then op (Op.reshape (s := s) (t := t) h) (fun _ _ _ _ => rfl) [⟨_, x⟩]
  else throw s!"TorchLean→IR: reshape: {repr s} and {repr t} differ in size"

/-- The exchange of the axes `a` and `b` of a value of shape `s`, declared at `t`. -/
private def swap {s : Shape} (t : Shape) (a b : Nat) (x : Ref α s) : RecordM α σ (Ref α t) :=
  match s.perm? (((Array.range s.rank).map (Equiv.swapCore a b)).map Int.ofNat) with
  | some perm => op (Op.permute perm (s.permute perm) rfl) (fun _ _ _ _ => rfl) [⟨_, x⟩]
  | none => throw s!"TorchLean→IR: permute: axes {a} and {b} of {repr s}"

/-- The softmax of a value of shape `s` over its last dimension, hard-masked when `mask` gives the
position of a Boolean mask of shape `s`, which runs after the value is resolved: `Op.maskedSoftmax`
of the two. -/
private def softmaxLast {s : Shape} (mask : Option (RecordM α σ Nat)) (x : Ref α s) :
    RecordM α σ (Ref α s) :=
  if h : s.rank - 1 < s.rank then
    match mask with
    | none => op (Op.softmax ⟨s.rank - 1, h⟩) (fun _ _ _ _ => rfl) [⟨_, x⟩]
    | some m => do
        let xId ← materialize x
        let mId ← m
        push (Op.maskedSoftmax ⟨s.rank - 1, h⟩) (fun _ _ _ _ => rfl) [xId, mId]
  else throw "TorchLean→IR: softmax of a scalar"

/-- The position of the mask `mask` of shape `s` repeated along the leading shape `lead`: a constant
mask repeated on the host into one constant at `lead ++ s`, and a recorded one broadcast there by a
Boolean `Op.broadcast` step after its position is checked. -/
private def maskOver {s : Shape} (lead : Shape) : Ref Bool s → RecordM α σ Nat
  | .const m | .state _ _ m =>
    materialize.constant (.bool (lead ++ s)) (Tensor.broadcastLeading lead m)
  | .node id => do
      let id ← position (.bool s) id
      let cb := Shape.canBroadcastTo_concat_right lead s
      append (Op.broadcast cb.dims cb.broadcastDims .bool) (fun _ _ _ _ => rfl) [id]

/-- Softmax over the last dimension of the scores, hard-masked by `mask` repeated over the batch
axes when given (`maskOver`), then the product with `weights` and the matrix product with
`value`. -/
private def attentionFromScores {batch : Shape} {rows keys width : Nat}
    (mask : Option (Ref Bool [rows, keys])) (scores : Ref α (batch ++ [rows, keys]))
    (value : Ref α (batch ++ [keys, width])) (weights : Option (Ref α (batch ++ [rows, keys]))) :
    RecordM α σ (Ref α (batch ++ [rows, width])) := do
  let probabilities ← softmaxLast (mask.map (maskOver batch)) scores
  match weights with
  | none => product probabilities value none
  | some weights =>
    let weighted : Ref α (batch ++ [rows, keys]) ←
      op (Op.mul (s := batch ++ [rows, keys])) (fun _ _ _ _ => rfl)
        [⟨_, probabilities⟩, ⟨_, weights⟩]
    product weighted value none

/-- Scaled dot-product attention over the leading shape `batch`: the key with its last two axes
exchanged, the scaled product with the query, the softmax over the keys (hard-masked by `mask`
repeated over the batch axes when given, `maskOver`) and the product with the value. -/
private def scaledDotProductAttention {batch : Shape} {rows keys depth width : Nat}
    (mask : Option (Ref Bool [rows, keys])) (query : Ref α (batch ++ [rows, depth]))
    (key : Ref α (batch ++ [keys, depth])) (value : Ref α (batch ++ [keys, width]))
    (scale : Ref α []) : RecordM α σ (Ref α (batch ++ [rows, width])) := do
  let keyT : Ref α (batch ++ [depth, keys]) ← swap _ batch.rank (batch.rank + 1) key
  let scores : Ref α (batch ++ [rows, keys]) ← product query keyT (some scale)
  let probabilities ← softmaxLast (mask.map (maskOver batch)) scores
  product probabilities value none

/-- The rows of `x` projected by the weight `w`, stored `[out, in]` as a linear map's: `Op.linear`
over the rows with a zero bias, as `MultiheadAttention.project`. -/
private def project {m inDim outDim : Nat} (w : Ref α [outDim, inDim]) (x : Ref α [m, inDim]) :
    RecordM α σ (Ref α [m, outDim]) :=
  op (Op.linear (lead := [m]) (inDim := inDim) (outDim := outDim)) (fun _ _ _ _ => rfl)
    [⟨_, w⟩, ⟨_, .const (Tensor.zeros [outDim])⟩, ⟨_, x⟩]

/-- Multi-head attention on one sample: the three projections (`project`), each reshaped to
`[n, numHeads, headDim]` and with its token and head axes exchanged, the scores scaled by
`1 / Attention.scaleDenominator headDim`, the softmax over the keys (hard-masked when given), the
value product, the exchange back, the reshape to `[n, numHeads * headDim]` and the output
projection. -/
private def multiheadAttention {n numHeads dModel headDim : Nat}
    (wq wk wv : Ref α [numHeads * headDim, dModel]) (wo : Ref α [dModel, numHeads * headDim])
    (x : Ref α [n, dModel]) (mask : Option (Ref Bool [n, n])) :
    RecordM α σ (Ref α [n, dModel]) := do
  let q : Ref α [n, numHeads * headDim] ← project wq x
  let k : Ref α [n, numHeads * headDim] ← project wk x
  let v : Ref α [n, numHeads * headDim] ← project wv x
  -- Each projected coordinate is `(head, coordinate-within-head)` in row-major order. Reshaping
  -- each token first and then moving the head axis outward keeps that reading. A single reshape
  -- of `(n, numHeads * headDim)` to `(numHeads, n, headDim)` would give each head the wrong
  -- features.
  let qProjected : Ref α [n, numHeads, headDim] ← reshape _ q
  let kProjected : Ref α [n, numHeads, headDim] ← reshape _ k
  let vProjected : Ref α [n, numHeads, headDim] ← reshape _ v
  let qh : Ref α [numHeads, n, headDim] ← swap _ 0 1 qProjected
  let kh : Ref α [numHeads, n, headDim] ← swap _ 0 1 kProjected
  let vh : Ref α [numHeads, n, headDim] ← swap _ 0 1 vProjected
  let kt : Ref α [numHeads, headDim, n] ← swap _ 1 2 kh
  let invScale : α := 1 / Attention.scaleDenominator (α := α) headDim
  let scores : Ref α [numHeads, n, n] ←
    product (batch := [numHeads]) qh kt (some (.const (Tensor.scalar invScale)))
  let attn ← softmaxLast (mask.map (maskOver [numHeads])) scores
  let outHeads : Ref α [numHeads, n, headDim] ← product (batch := [numHeads]) attn vh none
  -- Moving the head axis back inward returns to the token-major projected layout.
  let swapped : Ref α [n, numHeads, headDim] ← swap _ 0 1 outHeads
  let concat : Ref α [n, numHeads * headDim] ← reshape _ swapped
  project wo concat

/-- The slice `[start, start + len)` of a value of shape `s` along its first axis, declared at
`t`. -/
private def sliceFirst {s : Shape} (t : Shape) (start len : Nat) (x : Ref α s) :
    RecordM α σ (Ref α t) :=
  match sliceDims s #[0] #[start] #[start + len] #[1] with
  | .ok ds => op (Op.slice ds.1 [start] [start + len] [1] ds.2) (fun _ _ _ _ => rfl) [⟨_, x⟩]
  | .error e => throw e

/-- The concatenation of two values along their first axis, declared at `t`. -/
private def catFirst {s₁ s₂ : Shape} (t : Shape) (x : Ref α s₁) (y : Ref α s₂) :
    RecordM α σ (Ref α t) :=
  if h : 0 < s₁.rank then
    op (Op.cat (s := s₁) ⟨0, h⟩ [s₁.extent ⟨0, h⟩, s₂.headD 0]) (fun _ _ _ _ => rfl)
      [⟨_, x⟩, ⟨_, y⟩]
  else throw "TorchLean→IR: cat of a scalar"

/-- Multi-head attention of every sequence along the leading axes `batch`: each sequence alone, by
`mapBatch` along each leading axis, with the slices, reshapes and concatenations it makes. -/
private def multiheadAttentionOver {n numHeads dModel headDim : Nat}
    (wq wk wv : Ref α [numHeads * headDim, dModel]) (wo : Ref α [dModel, numHeads * headDim])
    (mask : Option (Ref Bool [n, n])) :
    (batch : Shape) → Ref α (batch ++ [n, dModel]) →
      RecordM α σ (Ref α (batch ++ [n, dModel]))
  | .scalar, x => multiheadAttention wq wk wv wo x mask
  | .dim _ inner, x =>
      mapBatch
        (pure (.const (Tensor.stackLeading (fun i : Fin 0 => Fin.elim0 i))))
        (fun x start len _ => sliceFirst _ start len x)
        (fun {_ s₂} x _ => reshape s₂ x)
        (fun x y => catFirst _ x y)
        (multiheadAttentionOver wq wk wv wo mask inner) x

/-- The window along the axes after the first of a pooling with the unit window along the first,
symmetric padding, unit dilation and floor mode, and `none` for any other pooling. -/
private def window? {r : Nat} (window : Shape.Window r) (ceilMode : Bool) :
    Option WindowConfig :=
  let spatial (f : Fin r → Nat) (i : Fin (r - 1)) : Nat := f ⟨i.val + 1, by have := i.isLt; omega⟩
  if (List.finRange r).all (fun a => (a.val != 0 || window.isUnitAt a) &&
      window.padLow a == window.padHigh a && window.dilation a == 1) && !ceilMode then
    some { spatialRank := r - 1
           kernel := Tensor.ofFn (spatial window.kernel)
           stride := Tensor.ofFn (spatial window.stride)
           padding := Tensor.ofFn (spatial window.padLow) }
  else none

end RecordM

variable {α : Type} [Storage α] [Context α] {σ : Shape}

/-- The positions of the operands of a list of ports, in port order: a reference is resolved
(`materialize`, `materializeData` at an index, Boolean or integer port, where a constant tensor
becomes a constant at the port), each before later operands add nodes. -/
private def RecordM.Args.ids :
    (ps : List Port) → Port.Args (Ref α) (Ref α) ps Ref → RecordM α σ (List Nat)
  | [], () => pure []
  | ⟨.value, _⟩ :: ps, (x, xs) => do
      let id ← RecordM.materialize x
      pure (id :: (← ids ps xs))
  | ⟨.frozen, _⟩ :: ps, (x, xs) => do
      let id ← RecordM.materialize x
      pure (id :: (← ids ps xs))
  | ⟨.detached, _⟩ :: ps, (x, xs) => do
      let id ← RecordM.materialize x
      pure (id :: (← ids ps xs))
  | ⟨.index b, s⟩ :: ps, (x, xs) => do
      let id ← RecordM.materializeData ⟨.index b, s⟩ (fun t => t) x
      pure (id :: (← ids ps xs))
  | ⟨.bool, s⟩ :: ps, (x, xs) => do
      let id ← RecordM.materializeData ⟨.bool, s⟩ (fun t => t) x
      pure (id :: (← ids ps xs))
  | ⟨.integer signed width, s⟩ :: ps, (x, xs) => do
      let id ← RecordM.materializeData ⟨.integer signed width, s⟩ (fun t => t) x
      pure (id :: (← ids ps xs))

/-- The arguments of a model's call (`TorchLean.Port.Args`) in the form `IR.record` takes: frozen
data and the data of an index, Boolean or integer port are their references, and a rejected pure map
of a recorded output (`RecordM.mapData`) is reported here. Every other argument, a frozen reference
included, passes unchanged. -/
def RecordM.Args.ofPortArgs (ps : List Port)
    (args : Port.Args (Ref α) (Port.FrozenArg (Ref α) (RecordM.Data α)) ps RecordM.Data) :
    RecordM α σ (Port.Args (Ref α) (Ref α) ps RecordM.Ref) :=
  List.TProd.mapM (Port.Slot.mapM pure (fun | .data x => StateT.lift x | .ref r => pure r) pure
    (fun x => StateT.lift x)) ps args

/-- The rejection of a random operator: graph random nodes derive their keys from node positions,
while eager and typed execution count random calls. -/
def randomRefusal : String :=
  "TorchLean→IR: random invocation keys are not represented by node-indexed IR randomness"

/-- The rejection of an operator outside the verifier fragment, named by its codec tag. -/
private def refusal {ins outs : List Port} (op : Op ins outs) : String :=
  s!"TorchLean→IR: {op.tag} is outside the verifier IR fragment"

/-- `Op.conv` (`o`) on the kernel `w`, the bias `b` and the input `xr`, at any leading shape `lead`
(the input `lead ++ [inC, spatial..]`), where the dimension numbers are channels first (the kernel
`[outC, inC, window..]`), the dilation is one, the padding is symmetric and there is one group. It
is one step of `o`, after the IR's convolution contract, and its kernel and bias must be constants
that become constants after the input is resolved. Any other convolution is rejected with the
message `refused`. -/
private def recordConv {s k x y : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (o : Op [.value k, .value [k.extent (dims.kernel ⟨0, by omega⟩)], .value x] [.value y])
    (spec : o.HasRuleEverywhere) (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat)
    (lead : Shape) (refused : String) (w : RecordM.Ref α k)
    (b : RecordM.Ref α [k.extent (dims.kernel ⟨0, by omega⟩)]) (xr : RecordM.Ref α x) :
    RecordM α σ (RecordM.Ref α y) := do
  if (∀ p, (dims.input p).val = p.val) ∧ (∀ p, (dims.kernel p).val = p.val) ∧
      (∀ i, dilation i = 1) ∧ (∀ i, padLow i = padHigh i) ∧ groups = 1 then do
    let padding : Tensor Nat [r] := Tensor.ofFn padLow
    RecordM.requireContract <|
      IR.inferConvOutShape "conv"
        { spatialRank := r,
          kernel := Tensor.ofFn fun i => k.extent (dims.kernel ⟨i.val + 2, by omega⟩),
          stride := Tensor.ofFn stride, padding := padding, dilation := Tensor.full [r] 1,
          paddingAfter := padding, groups := 1, channelAxis := lead.length,
          inChannels := k.extent (dims.kernel ⟨1, by omega⟩),
          outChannels := k.extent (dims.kernel ⟨0, by omega⟩) } x
    let _ ← RecordM.getConst w
    let _ ← RecordM.getConst b
    let xId ← RecordM.materialize xr
    let wId ← RecordM.materialize w
    let bId ← RecordM.materialize b
    RecordM.push o spec [wId, bId, xId]
  else throw refused

/-- Record the registered operator `op` on `args` as one step of itself and return its outputs, for
an operator with a rule in the table (`Op.isRuleAdmissible`) that reads no optional capability. -/
def recordAll {ins outs : List Port} (op : Op ins outs)
    (args : Port.Args (RecordM.Ref α) (RecordM.Ref α) ins RecordM.Ref) :
    RecordM α σ (Port.Outs (RecordM.Ref α) outs RecordM.Data) :=
  if hr : op.isRuleAdmissible = true then
    if hn : op.need = .none then do
      RecordM.pushAll op (Op.hasRuleEverywhere_of_isRuleAdmissible hr hn)
          (← RecordM.Args.ids ins args)
    else throw s!"TorchLean→IR: {op.tag} reads an optional capability \
      of the scalar"
  else throw (refusal op)

/-- Record the registered operator `op` on `args`: append its steps to the graph and return its
value output. -/
def record {ins rest : List Port} {s : Shape} (op : Op ins (.value s :: rest))
    (args : Port.Args (RecordM.Ref α) (RecordM.Ref α) ins RecordM.Ref) :
    RecordM α σ (RecordM.Ref α s) :=
  match op, args with
  | .scale (s := s), (x, c, ()) => do
      -- `x * c` with the constant scalar `c` filled to the shape of `x`.
      let c ← RecordM.getConst c
      RecordM.op (Op.mul (s := s)) (fun _ _ _ _ => rfl)
        [⟨_, x⟩, ⟨_, .const (Tensor.full s c.item)⟩]
  | .clamp (s := s) .both .frozen .interior, (x, lo, hi, ()) => do
      match Algebraic.detach? (α := α) with
      | some _ =>
          throw
            ("TorchLean→IR: clamp with scalar differentiation metadata is outside the " ++
              "verifier IR fragment; use eager execution for conditional " ++
              "tangent clearing.")
      | none =>
          -- `min hi (max lo x)`, with constant bounds.
          let lo ← RecordM.getConst lo
          let hi ← RecordM.getConst hi
          let y : RecordM.Ref α s ← RecordM.op (Op.maximum (s := s)) (fun _ _ _ _ => rfl)
            [⟨_, .const (Tensor.full s lo.item)⟩, ⟨_, x⟩]
          RecordM.op (Op.minimum (s := s)) (fun _ _ _ _ => rfl)
            [⟨_, .const (Tensor.full s hi.item)⟩, ⟨_, y⟩]
  | .indexAt (s := s) dim index, (x, ()) => do
      -- A slice of length one along `dim`, then a reshape that drops the axis.
      let sliced : RecordM.Ref α (s.set dim 1) ←
        match sliceDims s #[dim.val] #[index.val] #[index.val + 1] #[1] with
        | .ok ds =>
            RecordM.op (Op.slice ds.1 [index.val] [index.val + 1] [1] ds.2) (fun _ _ _ _ => rfl)
              [⟨_, x⟩]
        | .error e => throw e
      RecordM.reshape (s.eraseIdx dim) sliced
  | .rfft (s := [b, m]) ⟨1, h1⟩ n hn, (x, ()) =>
      if h : m = n then do
        -- The product with the dense basis `RealFFT.forwardMatrix n` (`Fourier.denseRFFT`).
        let packed : RecordM.Ref α [b, (n / 2 + 1) * 2] ←
          RecordM.product (batch := []) (h ▸ x) (.const (RealFFT.forwardMatrix n)) none
        RecordM.reshape [b, n / 2 + 1, 2] packed
      else (·.1) <$> recordAll (.rfft (s := [b, m]) ⟨1, h1⟩ n hn) (x, ())
  | .irfft (s := [b, m]) ⟨1, h1⟩ n hn, (x, ()) =>
      if m = n / 2 + 1 then do
        -- The product with the dense basis `RealFFT.inverseMatrix n` (`Fourier.denseIRFFT`).
        let packed : RecordM.Ref α [b, (n / 2 + 1) * 2] ← RecordM.reshape _ x
        RecordM.product (batch := []) packed (.const (RealFFT.inverseMatrix n)) none
      else (·.1) <$> recordAll (.irfft (s := [b, m]) ⟨1, h1⟩ n hn) (x, ())
  | .attentionFromScores masking .weighted, (scores, value, weights, mask) =>
      RecordM.attentionFromScores (Op.maskArg? masking mask) scores value (some weights)
  | .attentionFromScores masking .unweighted, (scores, value, mask) =>
      RecordM.attentionFromScores (Op.maskArg? masking mask) scores value none
  | .scaledDotProductAttention masking .twoPass, (query, key, value, scale, mask) =>
      RecordM.scaledDotProductAttention (Op.maskArg? masking mask) query key value scale
  | .scaledDotProductAttention _ (.online _), _ =>
      throw ("TorchLean→IR: scaled dot-product attention with the online softmax schedule is " ++
        "outside the verifier IR fragment; use the two-pass schedule.")
  | .multiheadAttention (batch := .scalar) _ masking, (wq, wk, wv, wo, x, mask) =>
      RecordM.multiheadAttention wq wk wv wo x (Op.maskArg? masking mask)
  | .multiheadAttention (batch := .dim (b + 1) inner) _ masking, (wq, wk, wv, wo, x, mask) =>
      RecordM.multiheadAttentionOver wq wk wv wo (Op.maskArg? masking mask) (.dim (b + 1) inner) x
  | .conv dims stride padLow padHigh dilation groups (lead := lead) hlead hx hy valid,
      (w, b, x, ()) =>
      recordConv dims (.conv dims stride padLow padHigh dilation groups hlead hx hy valid)
        (fun _ _ _ _ => rfl) stride padLow padHigh dilation groups lead
        (refusal (Op.conv dims stride padLow padHigh dilation groups hlead hx hy valid)) w b x
  | .linear (lead := lead) (inDim := inDim) (outDim := outDim), (w, b, x, ()) => do
      -- The parameters must be constants: `getConst` rejects a graph value.
      let _ ← RecordM.getConst w
      let _ ← RecordM.getConst b
      let xId ← RecordM.materialize x
      let wId ← RecordM.materialize w
      let bId ← RecordM.materialize b
      RecordM.push (Op.linear (lead := lead) (inDim := inDim) (outDim := outDim))
        (fun _ _ _ _ => by cases lead <;> rfl) [wId, bId, xId]
  | .layerNorm hlead hnormalized hx, (x, gamma, beta, epsilon, ()) => do
      let _ ← RecordM.getConst gamma
      let _ ← RecordM.getConst beta
      let _ ← RecordM.getConst epsilon
      let xId ← RecordM.materialize x
      let gId ← RecordM.materialize gamma
      let bId ← RecordM.materialize beta
      let eId ← RecordM.materialize epsilon
      RecordM.push (Op.layerNorm hlead hnormalized hx) (fun _ _ _ _ => rfl)
        [xId, gId, bId, eId]
  | .batchNormRunning dim, (x, gamma, beta, mean, var, epsilon, ()) => do
      let _ ← RecordM.getConst gamma
      let _ ← RecordM.getConst beta
      let _ ← RecordM.getConst mean
      let _ ← RecordM.getConst var
      let _ ← RecordM.getConst epsilon
      let xId ← RecordM.materialize x
      let gId ← RecordM.materialize gamma
      let bId ← RecordM.materialize beta
      let mId ← RecordM.materialize mean
      let vId ← RecordM.materialize var
      let eId ← RecordM.materialize epsilon
      RecordM.push (Op.batchNormRunning dim) (fun _ _ _ _ => rfl) [xId, gId, bId, mId, vId, eId]
  | .pool (s := s₀) pop window ceilMode order, (x, ()) =>
      let name? : Option String := match pop with
        | .max => some "max_pool"
        | .avg true => some "avg_pool"
        | _ => none
      match name?, RecordM.window? window ceilMode with
      | some name, some config => do
          RecordM.requireContract <| IR.inferWindowOutShape name config s₀
          RecordM.op (Op.pool pop window ceilMode order)
            (fun _ _ _ _ => by cases order <;> rfl) [⟨_, x⟩]
      | _, _ =>
          throw ("TorchLean→IR: pooling other than max or padded average with the unit " ++
            "window along the first axis, symmetric padding, unit dilation and floor mode, is " ++
            "outside the verifier IR fragment")
  | .rand _, () => throw randomRefusal
  | .randn _, () => throw randomRefusal
  | .bernoulli _, _ => throw randomRefusal
  | op, args => (·.1) <$> recordAll op args

instance : Ops (m := RecordM α σ) (α := α) where
  Ref := RecordM.Ref α
  DataRef := RecordM.Data
  const := fun {_s} t => pure (.const t)
  dataConst := fun t => .ok (.const t)
  mapData := RecordM.mapData
  observe := fun _ =>
    throw "TorchLean→IR: eager scalar control is outside the verifier IR fragment"
  applyAll := fun {ins outs} op [_supported : Op.Supported α op] args =>
    match outs, op with
    | [⟨.value, _⟩], op => do (fun v => (v, ())) <$> record op (← RecordM.Args.ofPortArgs ins args)
    | _, op => do recordAll op (← RecordM.Args.ofPortArgs ins args)
  applyRandom := fun {_ _} _ _ _ => throw randomRefusal
  atomic := id
  fail := fun message => throw message

/-- Record `model` on the graph input, its last argument, with the tensors `params` as the slots
of its state, each trainable when its role in `roles` is (none by default): the recorded state and
the position of the output, a constant when the output is a constant. -/
def recordForward {paramShapes : List Shape} {inShape outShape : Shape}
    (model : Program α (paramShapes ++ [inShape]) outShape)
    (params : TensorPack α paramShapes) (roles : StateRoles paramShapes := .all .frozen) :
    Except String ((st : RecordState α inShape) ×
      {out : Fin st.ports.toList.length // st.ports.toList.get out = .value outShape}) :=
  let rec slots : {shapes : List Shape} → Nat → StateRoles shapes → TensorPack α shapes →
      Pack (RecordM.Ref α) shapes
    | [], _, .nil, .nil => .nil
    | _ :: shapes, k, .cons role roles, .cons tensor tensors =>
        .cons (.state k role.requiresGrad tensor)
          (slots (shapes := shapes) (k + 1) roles tensors)
  let build : RecordM α inShape Nat := do
    let x : RecordM.Ref α inShape ← RecordM.input
    let allRefs : Pack (RecordM.Ref α) (paramShapes ++ [inShape]) :=
      Pack.append (ss₁ := paramShapes) (ss₂ := [inShape])
        (slots 0 roles params) (.cons x .nil)
    let outRef ← CurriedRef.uncurry
      (Ref := fun s => RecordM.Ref α s) (ss := paramShapes ++ [inShape])
        (model (m := RecordM α inShape))
      allRefs
    RecordM.materialize outRef
  match build.run .init with
  | .error e => .error e
  | .ok (outId, st) =>
      if h : outId < st.portArray.size then
        if hp : st.portArray[outId] = .value outShape then
          .ok ⟨st, ⟨outId, by simpa [← st.toList_portArray] using h⟩,
            by simpa [← st.toList_portArray] using hp⟩
        else .error s!"TorchLean→IR: node {outId} has port {repr st.portArray[outId]}, \
          not {repr (Port.value outShape)}"
      else .error s!"TorchLean→IR: node {outId} is not in the recorded graph"

end TorchLean.IR
