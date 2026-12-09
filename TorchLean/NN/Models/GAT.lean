/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder

/-!
# Graph attention networks

A graph attention layer (Veličković et al., Section 2.1) updates each node of a graph from its
neighbors. Each of `heads` heads projects the node features by a weight shared over the nodes,
`h = W x`, scores every edge `j → i` by `e_ij = LeakyReLU(aᵀ [h_i ‖ h_j])` (eq. (1) and (3)),
normalizes the scores over the neighbors of `i` by a softmax (eq. (2)) and sums the neighbors'
projected features with these weights (eq. (4)). The heads are concatenated, eq. (5), or averaged,
eq. (6).

- `nn.gatConv` is the layer on one graph of `n` nodes, PyTorch Geometric's `GATConv`. The score
  splits as `a_dstᵀ h_i + a_srcᵀ h_j`: two products batched over the heads give each node's target
  and source score, which `functional.add` broadcasts to their common shape, the `heads × n × n`
  score matrix, and adds. `Op.leakyReLU` follows, and `functional.attentionFromScores` takes the
  softmax over the neighbors under the adjacency mask and the weighted sum of the neighbors'
  features. With `dropout` the attention weights go through `functional.dropout` in training, as in
  `nn.Layer.multiheadAttention`.
- `nn.gat` is the paper's two-layer network for node classification (Section 3.3): dropout, a
  layer of `heads` concatenated heads, the activation (ELU), dropout again and an output layer
  averaging `outputHeads` heads into the class scores.

`GATConv.adjacency n edges` is the mask of PyTorch Geometric's `edge_index` pairs
`(source, target)`. A node with no neighbor and no self-loop gets zero features before the bias,
as the masked softmax gives it no weights.

The leaky ReLU and the ELU have no LibTorch kernel; on CUDA they run on TorchLean's generated
kernels (`LibTorch.OpKernel.generated`).

References:

- P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò and Y. Bengio, "Graph Attention
  Networks", ICLR 2018. https://arxiv.org/abs/1710.10903
- PyTorch Geometric 2.6, `torch_geometric.nn.conv.GATConv` and `torch_geometric.nn.models.GAT`.
-/

@[expose] public section

namespace TorchLean

open Ops
open scoped TorchLean.nn.Sequential

namespace nn

/-- One graph attention layer. -/
structure GATConv.Config where
  /-- Features of each head. -/
  outChannels : Nat
  /-- Attention heads. -/
  heads : Nat := 1
  /-- Concatenate the heads (`heads * outChannels` features) or average them (`outChannels`). -/
  concat : Bool := true
  /-- Slope of the leaky ReLU on the scores, PyTorch Geometric's `0.2`. -/
  negativeSlope : Rat := 1 / 5
  /-- Dropout probability on the attention weights in training. -/
  dropout : Option Float := none
  /-- Attend from every node to itself as well as to its neighbors. -/
  addSelfLoops : Bool := true
  /-- Add a learned bias to the output. -/
  bias : Bool := true

namespace GATConv

/-- The mask of the edges `(source, target)`, PyTorch Geometric's `edge_index` columns: entry
`[i, j]` is `true` when an edge runs from `j` to `i`, so that node `i` attends to node `j`. An
undirected graph lists each edge both ways. -/
def adjacency (n : Nat) (edges : List (Nat × Nat)) : Tensor Bool [n, n] :=
  Tensor.stackLeading fun i => Tensor.stackLeading fun j =>
    Tensor.scalar (edges.contains (j.1, i.1))

namespace Config

/-- The features of a node: `heads * outChannels` concatenated, `outChannels` averaged. -/
def outputWidth (config : GATConv.Config) : Nat :=
  if config.concat then config.heads * config.outChannels else config.outChannels

/-- The mask the layer attends under: `adjacency`, and the diagonal with `addSelfLoops`. -/
def mask (config : GATConv.Config) {n : Nat} (adjacency : Tensor Bool [n, n]) :
    Tensor Bool [n, n] :=
  if config.addSelfLoops then
    Tensor.zipWith (· || ·) adjacency
      (Tensor.stackLeading fun i => Tensor.stackLeading fun j => Tensor.scalar (decide (i = j)))
  else adjacency

/-- Positive widths and heads and a dropout probability in `[0, 1]`. -/
def validate (config : GATConv.Config) (inChannels : Nat) : Except String Unit := do
  if inChannels = 0 || config.outChannels = 0 then
    throw "GATConv: channel counts must be positive"
  if config.heads = 0 then throw "GATConv: head count must be positive"
  match config.dropout with
  | none => pure ()
  | some p =>
      unless functional.isInUnitInterval p do
        throw s!"GATConv: dropout probability must be finite and in [0, 1], got {p}"

end Config

/-- The attention of every head over the graph, `heads × n × width`, before the heads are joined:
the projection `W x` of each node (one `functional.linear` at the leading shape `[n]`, no bias,
with the weight `[heads * width, inChannels]` in the layout of `Linear`) split into heads, the
scores `LeakyReLU(a_dstᵀ h_i + a_srcᵀ h_j)` of the edges allowed by `mask`, and the
softmax-weighted sum of the neighbors' projections, with dropout of the weights when `dropout?`
is set and `training` (`functional.attentionFromScores`). -/
def forward {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {n inChannels heads width : Nat}
    (weight : Ref (m := m) (α := α) [heads * width, inChannels])
    (source target : Ref (m := m) (α := α) [heads, width])
    (negativeSlope : Rat) (mask : Tensor Bool [n, n]) (dropout? : Option Float) (seed : Nat)
    (training : Bool) (input : Ref (m := m) (α := α) [n, inChannels]) :
    m (Ref (m := m) (α := α) [heads, n, width]) := do
  let projected ← functional.linear (m := m) (α := α) (leadingShape := [n]) input weight
  let split ← Ops.apply (m := m) (α := α)
    (.reshape (s := [n, heads * width]) (t := [n, heads, width]) (by simp)) (projected, ())
  let features ← Ops.apply (m := m) (α := α)
    (.permute (s := [n, heads, width]) (Shape.adjacentSwap [n, heads, width] 0)
      (Shape.swapAdjacentAtDepth [n, heads, width] 0) (by tensor_shape)) (split, ())
  -- The score of every node against one attention vector per head, `heads × n × 1`.
  let score := fun (attention : Ref (m := m) (α := α) [heads, width]) => do
    let column ← Ops.apply (m := m) (α := α)
      (.reshape (s := [heads, width]) (t := [heads, width, 1]) (by simp)) (attention, ())
    Ops.apply (m := m) (α := α)
      (.matmul (batchA := [heads]) (batchB := [heads]) (batch := [heads]) (m := n) (n := width)
        (p := 1) false false (fun h => nomatch h) (fun h => nomatch h)
        (Shape.CanBroadcastTo.refl _) (Shape.CanBroadcastTo.refl _)) (features, column, ())
  let sourceScores ← score source
  let targetScores ← score target
  let sourceRow ← Ops.apply (m := m) (α := α)
    (.reshape (s := [heads, n, 1]) (t := [heads, 1, n]) (by simp))
    (sourceScores, ())
  -- Entry `[h, i, j]` is `a_dstᵀ h_i + a_srcᵀ h_j` of head `h`.
  let scores ← functional.add (m := m) (α := α) targetScores sourceRow
  let scores ← (Activation.Kind.leakyReLU negativeSlope).forward (m := m) (α := α) scores
  functional.attentionFromScores (m := m) (α := α) (batch := [heads]) (rows := n) (keys := n)
    (width := width) scores features (some mask) dropout? seed training

/-- The heads of `GATConv.forward` joined into the features of each node: concatenated in head
order, `n × heads * width`, or averaged, `n × width`. -/
def join {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {n heads width : Nat} (concat : Bool) (attended : Ref (m := m) (α := α) [heads, n, width]) :
    m (Ref (m := m) (α := α) [n, if concat then heads * width else width]) :=
  match concat with
  | true => do
      let nodeMajor ← Ops.apply (m := m) (α := α)
        (.permute (s := [heads, n, width]) (Shape.adjacentSwap [heads, n, width] 0)
          (Shape.swapAdjacentAtDepth [heads, n, width] 0) (by tensor_shape)) (attended, ())
      Ops.apply (m := m) (α := α)
        (.reshape (s := [n, heads, width]) (t := [n, heads * width]) (by simp)) (nodeMajor, ())
  | false =>
      Ref.cast (Shape.reduce_singleton _ ⟨0, Shape.AxisInBounds.proof⟩) <$>
        Ops.apply (m := m) (α := α)
          (.mean (s := [heads, n, width]) [⟨0, Shape.AxisInBounds.proof⟩] false)
          (attended, ())

end GATConv

/-- A graph attention layer on a graph of `n` nodes with `inChannels` features, attending along
`adjacency` (`[i, j]` is `true` when node `i` reads node `j`, as `GATConv.adjacency` builds it)
and from each node to itself when `config.addSelfLoops`. The state is the weight
`[heads * outChannels, inChannels]` (PyTorch Geometric's `lin.weight`), the source and target
attention vectors `[heads, outChannels]`, all Glorot uniform as in PyTorch Geometric, and with
`config.bias` the bias `[outputWidth]`, zero. PyTorch analogue:
`torch_geometric.nn.GATConv(inChannels, outChannels, heads, concat, negative_slope, dropout,
add_self_loops, bias=bias)` on the `edge_index` of `adjacency`. -/
def gatConv {n inChannels : Nat} (adjacency : Tensor Bool [n, n]) (config : GATConv.Config) :
    Builder (Sequential [n, inChannels] [n, config.outputWidth]) :=
  match config.validate inChannels with
  | .error message => pure <| Sequential.invalid _ _ "GATConv" message
  | .ok () =>
  let heads := config.heads
  let width := config.outChannels
  let weightInit : Init.Scheme := .xavierUniform inChannels (heads * width)
  let attentionInit : Init.Scheme := .xavierUniform heads width
  withInitializationSeed weightInit fun weightSeed =>
  withInitializationSeed attentionInit fun sourceSeed =>
  withInitializationSeed attentionInit fun targetSeed =>
  withDropoutSeed config.dropout fun dropoutSeed =>
  let mask := config.mask adjacency
  let weightShapes : List Shape := [[heads * width, inChannels], [heads, width], [heads, width]]
  let biasShape : Shape := [config.outputWidth]
  let biasShapes := Layer.optionalShapes config.bias biasShape ++ []
  let weightPlan : Init.Plan weightShapes :=
    .cons (Init.Source.scheme weightInit weightSeed) <|
    .cons (Init.Source.scheme attentionInit sourceSeed) <|
    .cons (Init.Source.scheme attentionInit targetSeed) .nil
  pure <| Sequential.fromLayer
    { kind := s!"GATConv({inChannels}, {width}, heads={heads}, concat={config.concat})"
      stateShapes := weightShapes ++ biasShapes
      init := weightPlan.append
        ((Layer.optionalInit config.bias biasShape (.scheme .zeros)).append .nil)
      roles := (StateRoles.all .trainable (ss := weightShapes)).append
        ((Layer.optionalRole config.bias biasShape .trainable).append .nil)
      validateConfig := do
        config.validate inChannels
        weightInit.validate
        attentionInit.validate
      forward := fun mode {α} _ _ => fun {m} _ _ =>
        CurriedRef.curry
          (Ref := fun shape => Ref (m := m) (α := α) shape)
          (ss := (weightShapes ++ biasShapes) ++ [[n, inChannels]])
          (β := m (Ref (m := m) (α := α) [n, config.outputWidth]))
          fun arguments => do
            let (state, input) := Pack.unsnoc arguments
            let .cons weight (.cons source (.cons target extra)) := state
            let (bias, _) := Layer.takeOptional config.bias biasShape extra
            let attended ← GATConv.forward (m := m) (α := α) weight source target
              config.negativeSlope mask config.dropout dropoutSeed (mode == Mode.train) input
            let joined ← GATConv.join (m := m) (α := α) config.concat attended
            let joined : Ref (m := m) (α := α) [n, config.outputWidth] := Ref.cast rfl joined
            match bias with
            | none => pure joined
            | some bias =>
                functional.add (m := m) (α := α) joined bias }

/-- The two-layer graph attention network of Veličković et al., Section 3.3. -/
structure GAT.Config where
  /-- Features of each head of the hidden layer. -/
  hiddenChannels : Nat := 8
  /-- Heads of the hidden layer, concatenated. -/
  heads : Nat := 8
  /-- Class scores of each node. -/
  outChannels : Nat
  /-- Heads of the output layer, averaged. -/
  outputHeads : Nat := 1
  /-- Slope of the leaky ReLU on the attention scores. -/
  negativeSlope : Rat := 1 / 5
  /-- Dropout probability in training on the input of each layer and on its attention weights,
  the paper's `0.6`. -/
  dropout : Option Float := none
  /-- The activation after the hidden layer. -/
  activation : Activation.Kind := .elu 1
  /-- Attend from every node to itself as well as to its neighbors. -/
  addSelfLoops : Bool := true

namespace GAT.Config

/-- The hidden layer: `heads` heads of `hiddenChannels` features, concatenated. -/
def hidden (config : GAT.Config) : GATConv.Config :=
  { outChannels := config.hiddenChannels, heads := config.heads
    negativeSlope := config.negativeSlope, dropout := config.dropout
    addSelfLoops := config.addSelfLoops }

/-- The output layer: `outputHeads` heads of `outChannels` class scores, averaged. -/
def output (config : GAT.Config) : GATConv.Config :=
  { outChannels := config.outChannels, heads := config.outputHeads, concat := false
    negativeSlope := config.negativeSlope, dropout := config.dropout
    addSelfLoops := config.addSelfLoops }

end GAT.Config

/-- The two-layer graph attention network on a graph of `n` nodes with `inChannels` features:
dropout, `gatConv adjacency config.hidden`, the activation, dropout and
`gatConv adjacency config.output`, giving `outChannels` class scores per node. Train it with the
cross-entropy over the class axis on the labeled nodes. PyTorch analogue:
`torch_geometric.nn.models.GAT(inChannels, hiddenChannels, 2, outChannels, dropout, act='elu',
heads=heads)`, whose output layer has one head. -/
def gat {n inChannels : Nat} (adjacency : Tensor Bool [n, n]) (config : GAT.Config) :
    Builder (Sequential [n, inChannels] [n, config.outChannels]) := do
  let dropoutLayer : (width : Nat) → Builder (Sequential [n, width] [n, width]) := fun width =>
    match config.dropout with
    | none => pure (Sequential.id [n, width])
    | some p => dropout (shape := [n, width]) p
  let inputDropout ← dropoutLayer inChannels
  let hidden ← gatConv (inChannels := inChannels) adjacency config.hidden
  let act ← activation (s := [n, config.hidden.outputWidth]) config.activation
  let hiddenDropout ← dropoutLayer config.hidden.outputWidth
  let output ← gatConv (inChannels := config.hidden.outputWidth) adjacency config.output
  pure (inputDropout >>> hidden >>> act >>> hiddenDropout >>> output)

end nn

end TorchLean
