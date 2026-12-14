/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Functional.Graph

/-!
# Graph attention networks

A graph attention layer (Veličković et al., Section 2.1) updates each node of a graph from its
neighbors. Each of `heads` heads projects the node features by a weight shared over the nodes,
`h = W x`, scores every edge `j → i` by `e_ij = LeakyReLU(aᵀ [h_i ‖ h_j])` (eq. (1) and (3)),
normalizes the scores over the neighbors of `i` by a softmax (eq. (2)) and sums the neighbors'
projected features with these weights (eq. (4)). The heads are concatenated, eq. (5), or averaged,
eq. (6).

- `nn.gatConv` is the layer on one graph of `n` nodes given as an edge list (`nn.Graph`, PyTorch
  Geometric's `edge_index`), PyTorch Geometric's `GATConv`. The score splits as
  `a_dstᵀ h_i + a_srcᵀ h_j`: each node's source and target score per head, `[n, heads]`
  (a product with the attention vector and a sum over the features), is read at every edge's
  source and target (`functional.gatherRows`) and added, so the scores are `[count, heads]`, one
  per edge. `Op.leakyReLU` follows, `functional.segmentSoftmax` normalizes them over the incoming
  edges of each node, with dropout of these weights in training (`functional.dropout`, one sample
  per edge and head), and each node sums its incoming edges' projected source features with these
  weights (`functional.scatterRows`). No `[heads, n, n]` tensor is built, on any backend.
- `nn.gat` is the paper's two-layer network for node classification (Section 3.3): dropout, a
  layer of `heads` concatenated heads, the activation (ELU), dropout again and an output layer
  averaging `outputHeads` heads into the class scores.

With `addSelfLoops` the layer attends along `graph.withSelfLoops`: its self-loops removed, then one
added at every node, as PyTorch Geometric does. A node with no incoming edge gets zero features
before the bias. Each listed edge counts once, so a repeated edge counts twice in the softmax, as in
PyTorch Geometric.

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

namespace Config

/-- The features of a node: `heads * outChannels` concatenated, `outChannels` averaged. -/
def outputWidth (config : GATConv.Config) : Nat :=
  if config.concat then config.heads * config.outChannels else config.outChannels

/-- The graph the layer attends along: `graph`, with its self-loops replaced by one at every node
when `addSelfLoops`. -/
def graph (config : GATConv.Config) {n : Nat} (graph : Graph n) : Graph n :=
  if config.addSelfLoops then graph.withSelfLoops else graph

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

/-- The attention of every head over the edges of `graph`, `n × heads × width`, before the heads
are joined: the projection `W x` of each node (one `functional.linear` at the leading shape `[n]`,
no bias, with the weight `[heads * width, inChannels]` in the layout of `Linear`) split into heads;
each node's source and target score `a_srcᵀ h_j` and `a_dstᵀ h_i` per head (`functional.mul` by
the attention vectors and `functional.sum` over the features); the score
`LeakyReLU(a_dstᵀ h_i + a_srcᵀ h_j)` of every edge `j → i`, read at its two ends
(`functional.gatherRows`); the softmax over the incoming edges of each node
(`functional.segmentSoftmax`), through `functional.dropout` when `dropout?` is set and `training`;
and at each node the sum over its incoming edges of the weight times the source's projection
(`functional.gatherRows`, `functional.mul`, `functional.scatterRows .sum` into zeros). -/
def forward {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {n inChannels heads width : Nat}
    (weight : Ref (m := m) (α := α) [heads * width, inChannels])
    (source target : Ref (m := m) (α := α) [heads, width])
    (negativeSlope : Rat) (graph : Graph n) (dropout? : Option Float) (seed : Nat)
    (training : Bool) (input : Ref (m := m) (α := α) [n, inChannels]) :
    m (Ref (m := m) (α := α) [n, heads, width]) := do
  let projected ← functional.linear (m := m) (α := α) (leadingShape := [n]) input weight
  let features ← Ops.apply (m := m) (α := α)
    (.reshape (s := [n, heads * width]) (t := [n, heads, width]) (by simp)) (projected, ())
  -- The score of every node against one attention vector per head, `n × heads`.
  let score := fun (attention : Ref (m := m) (α := α) [heads, width]) => do
    let weighted ← functional.mul (m := m) (α := α) features attention
    let total ← functional.sum (m := m) (α := α) weighted (some [⟨2, by simp⟩])
    pure (Ref.cast (m := m) (α := α) (t := [n, heads]) rfl total)
  let sourceScores ← functional.gatherRows (m := m) (α := α) (← score source) graph.source
  let targetScores ← functional.gatherRows (m := m) (α := α) (← score target) graph.target
  -- Entry `[k, h]` is `a_dstᵀ h_i + a_srcᵀ h_j` of head `h` at edge `k : j → i`.
  let scores ← Ops.apply (m := m) (α := α) (.add (s := [graph.count, heads]))
    (targetScores, sourceScores, ())
  let scores ← (Activation.Kind.leakyReLU negativeSlope).forward (m := m) (α := α) scores
  let attention ← functional.segmentSoftmax (m := m) (α := α) graph scores
  let attention ← match dropout? with
    | some p => functional.dropout (m := m) (α := α) attention p seed training
    | none => pure attention
  let column ← Ops.apply (m := m) (α := α)
    (.reshape (s := [graph.count, heads]) (t := [graph.count, heads, 1]) (by simp)) (attention, ())
  let messages ← functional.gatherRows (m := m) (α := α) projected graph.source
  let messages ← Ops.apply (m := m) (α := α)
    (.reshape (s := [graph.count, heads * width]) (t := [graph.count, heads, width]) (by simp))
    (messages, ())
  let weighted ← functional.mul (m := m) (α := α) column messages
  let weighted ← Ops.apply (m := m) (α := α)
    (.reshape (s := [graph.count, heads, width]) (t := [graph.count, heads * width]) (by simp))
    (weighted, ())
  let zeros ← functional.full (m := m) (α := α) [n, heads * width] 0
  let attended ← functional.scatterRows (m := m) (α := α) .sum zeros graph.target weighted
  Ops.apply (m := m) (α := α)
    (.reshape (s := [n, heads * width]) (t := [n, heads, width]) (by simp)) (attended, ())

/-- The heads of `GATConv.forward` joined into the features of each node: concatenated in head
order, `n × heads * width`, or averaged, `n × width`. -/
def join {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {n heads width : Nat} (concat : Bool) (attended : Ref (m := m) (α := α) [n, heads, width]) :
    m (Ref (m := m) (α := α) [n, if concat then heads * width else width]) :=
  match concat with
  | true =>
      Ops.apply (m := m) (α := α)
        (.reshape (s := [n, heads, width]) (t := [n, heads * width]) (by simp)) (attended, ())
  | false =>
      Ref.cast (Shape.reduce_singleton _ ⟨1, Shape.AxisInBounds.proof⟩) <$>
        Ops.apply (m := m) (α := α)
          (.mean (s := [n, heads, width]) [⟨1, Shape.AxisInBounds.proof⟩] false)
          (attended, ())

end GATConv

/-- A graph attention layer on a graph of `n` nodes with `inChannels` features, attending along
the edges of `graph` (edge `j → i` lets node `i` read node `j`), with its self-loops replaced by
one at every node when `config.addSelfLoops`. The state is the weight
`[heads * outChannels, inChannels]` (PyTorch Geometric's `lin.weight`), the source and target
attention vectors `[heads, outChannels]`, all Glorot uniform as in PyTorch Geometric, and with
`config.bias` the bias `[outputWidth]`, zero. PyTorch analogue:
`torch_geometric.nn.GATConv(inChannels, outChannels, heads, concat, negative_slope, dropout,
add_self_loops, bias=bias)` on the `edge_index` of `graph`. -/
def gatConv {n inChannels : Nat} (graph : Graph n) (config : GATConv.Config) :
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
  let edges := config.graph graph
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
              config.negativeSlope edges config.dropout dropoutSeed (mode == Mode.train) input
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
dropout, `gatConv graph config.hidden`, the activation, dropout and
`gatConv graph config.output`, giving `outChannels` class scores per node. Train it with the
cross-entropy over the class axis on the labeled nodes. PyTorch analogue:
`torch_geometric.nn.models.GAT(inChannels, hiddenChannels, 2, outChannels, dropout, act='elu',
heads=heads)`, whose output layer has one head. -/
def gat {n inChannels : Nat} (graph : Graph n) (config : GAT.Config) :
    Builder (Sequential [n, inChannels] [n, config.outChannels]) := do
  let dropoutLayer : (width : Nat) → Builder (Sequential [n, width] [n, width]) := fun width =>
    match config.dropout with
    | none => pure (Sequential.id [n, width])
    | some p => dropout (shape := [n, width]) p
  let inputDropout ← dropoutLayer inChannels
  let hidden ← gatConv (inChannels := inChannels) graph config.hidden
  let act ← activation (s := [n, config.hidden.outputWidth]) config.activation
  let hiddenDropout ← dropoutLayer config.hidden.outputWidth
  let output ← gatConv (inChannels := config.hidden.outputWidth) graph config.output
  pure (inputDropout >>> hidden >>> act >>> hiddenDropout >>> output)

end nn

end TorchLean
