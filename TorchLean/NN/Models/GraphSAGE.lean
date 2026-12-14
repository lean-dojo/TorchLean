/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Functional.Graph

/-!
# GraphSAGE

A GraphSAGE layer (Hamilton, Ying and Leskovec, Algorithm 1, with the mean aggregator) updates each
node from the mean of its in-neighbors' features and its own,
`W_l · mean_{j → i} x_j + b + W_r · x_i`, PyTorch Geometric's `SAGEConv` with `aggr="mean"` and
`root_weight=True`.

- `nn.sageConv` is the layer on a graph of `n` nodes given as an edge list (`nn.Graph`): the sum of
  the incoming edges' source rows (`functional.propagate`, no `[n, n]` tensor), divided at each node
  by its in-degree, `1` for a node without incoming edges (whose mean is then zero), as PyTorch
  Geometric's mean aggregation divides by the count clamped at one; then the two affine maps.
- `nn.graphSAGE` is PyTorch Geometric's two-layer `GraphSAGE`: a layer to `hiddenChannels`, the
  activation (ReLU), dropout in training, and a layer to `outChannels`.

References:

- W. L. Hamilton, R. Ying and J. Leskovec, "Inductive Representation Learning on Large Graphs",
  NeurIPS 2017, https://arxiv.org/abs/1706.02216
- PyTorch Geometric 2.6, `torch_geometric.nn.conv.SAGEConv` and
  `torch_geometric.nn.models.GraphSAGE`.
-/

@[expose] public section

namespace TorchLean

open Ops
open scoped TorchLean.nn.Sequential

namespace nn

/-- One GraphSAGE layer with the mean aggregator. -/
structure SAGEConv.Config where
  /-- Output features of each node. -/
  outChannels : Nat
  /-- Add a learned bias (to the neighbor term, as PyTorch Geometric's `lin_l`). -/
  bias : Bool := true

namespace SAGEConv

/-- Positive widths. -/
def Config.validate (config : SAGEConv.Config) (inChannels : Nat) : Except String Unit :=
  if inChannels = 0 || config.outChannels = 0 then
    .error "SAGEConv: channel counts must be positive"
  else .ok ()

/-- The in-degree of each node of `graph`, at least one, as a column `[n, 1]`: the divisor of the
mean aggregation. -/
def degrees {α : Type} [Storage α] [Context α] {n : Nat} (graph : Graph n) : Tensor α [n, 1] :=
  let degree := graph.inDegree
  Tensor.ofFlatFn fun i => ((max 1 degree[i.val]! : Nat) : α)

/-- The layer in any interpreter: the mean of the in-neighbors' rows (`functional.propagate`
without weights, then `Op.div` by `degrees graph` broadcast over the features), the affine map
`neighborWeight · mean + bias` and the linear map `rootWeight · x`, added. -/
def forward {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {n inChannels outChannels : Nat}
    (graph : Graph n) (neighborWeight : Ref (m := m) (α := α) [outChannels, inChannels])
    (bias : Option (Ref (m := m) (α := α) [outChannels]))
    (rootWeight : Ref (m := m) (α := α) [outChannels, inChannels])
    (input : Ref (m := m) (α := α) [n, inChannels]) :
    m (Ref (m := m) (α := α) [n, outChannels]) := do
  let summed ← functional.propagate (m := m) (α := α) graph input none
  let degree ← Ops.const (m := m) (α := α) (degrees graph)
  let divisor ← functional.broadcastTo (m := m) (α := α) (t := [n, inChannels]) degree
  let mean ← Ops.apply (m := m) (α := α) (.div (s := [n, inChannels]) .none)
    (summed, divisor, ())
  let neighbor ← functional.linear (m := m) (α := α) (leadingShape := [n]) mean neighborWeight
    bias
  let root ← functional.linear (m := m) (α := α) (leadingShape := [n]) input rootWeight
  Ops.apply (m := m) (α := α) (.add (s := [n, outChannels])) (neighbor, root, ())

end SAGEConv

/-- A GraphSAGE layer with the mean aggregator on a graph of `n` nodes with `inChannels` features,
along the edges of `graph` (edge `j → i` lets node `i` read node `j`). The state is the neighbor
weight `[outChannels, inChannels]` (PyTorch Geometric's `lin_l.weight`), the root weight
`[outChannels, inChannels]` (`lin_r.weight`), both Glorot uniform, and with `config.bias` the bias
`[outChannels]` of the neighbor term (`lin_l.bias`), zero. PyTorch analogue:
`torch_geometric.nn.SAGEConv(inChannels, outChannels, aggr="mean", bias=bias)` on the `edge_index`
of `graph`. -/
def sageConv {n inChannels : Nat} (graph : Graph n) (config : SAGEConv.Config) :
    Builder (Sequential [n, inChannels] [n, config.outChannels]) :=
  match config.validate inChannels with
  | .error message => pure <| Sequential.invalid _ _ "SAGEConv" message
  | .ok () =>
  let width := config.outChannels
  let weightInit : Init.Scheme := .xavierUniform inChannels width
  withInitializationSeed weightInit fun neighborSeed =>
  withInitializationSeed weightInit fun rootSeed =>
  let weightShapes : List Shape := [[width, inChannels], [width, inChannels]]
  let biasShape : Shape := [width]
  let biasShapes := Layer.optionalShapes config.bias biasShape ++ []
  let weightPlan : Init.Plan weightShapes :=
    .cons (Init.Source.scheme weightInit neighborSeed) <|
    .cons (Init.Source.scheme weightInit rootSeed) .nil
  pure <| Sequential.fromLayer
    { kind := s!"SAGEConv({inChannels}, {width}, edges={graph.count})"
      stateShapes := weightShapes ++ biasShapes
      init := weightPlan.append
        ((Layer.optionalInit config.bias biasShape (.scheme .zeros)).append .nil)
      roles := (StateRoles.all .trainable (ss := weightShapes)).append
        ((Layer.optionalRole config.bias biasShape .trainable).append .nil)
      validateConfig := do
        config.validate inChannels
        weightInit.validate
      forward := fun _ {α} _ _ => fun {m} _ _ =>
        CurriedRef.curry
          (Ref := fun shape => Ref (m := m) (α := α) shape)
          (ss := (weightShapes ++ biasShapes) ++ [[n, inChannels]])
          (β := m (Ref (m := m) (α := α) [n, width]))
          fun arguments => do
            let (state, input) := Pack.unsnoc arguments
            let .cons neighborWeight (.cons rootWeight extra) := state
            let (bias, _) := Layer.takeOptional config.bias biasShape extra
            SAGEConv.forward (m := m) (α := α) graph neighborWeight bias rootWeight input }

/-- PyTorch Geometric's two-layer GraphSAGE. -/
structure GraphSAGE.Config where
  /-- Features of the hidden layer. -/
  hiddenChannels : Nat
  /-- Output features of each node. -/
  outChannels : Nat
  /-- Dropout probability on the hidden features in training. -/
  dropout : Option Float := none
  /-- The activation after the hidden layer. -/
  activation : Activation.Kind := .relu

/-- The two-layer GraphSAGE on a graph of `n` nodes with `inChannels` features:
`sageConv graph` to `hiddenChannels`, the activation, dropout and `sageConv graph` to
`outChannels`. PyTorch analogue: `torch_geometric.nn.models.GraphSAGE(inChannels, hiddenChannels,
2, outChannels, dropout)`, whose activation is ReLU. -/
def graphSAGE {n inChannels : Nat} (graph : Graph n) (config : GraphSAGE.Config) :
    Builder (Sequential [n, inChannels] [n, config.outChannels]) := do
  let hidden ← sageConv (inChannels := inChannels) graph { outChannels := config.hiddenChannels }
  let act ← activation (s := [n, config.hiddenChannels]) config.activation
  let hiddenDropout ← match config.dropout with
    | none => pure (Sequential.id [n, config.hiddenChannels])
    | some p => dropout (shape := [n, config.hiddenChannels]) p
  let output ← sageConv (inChannels := config.hiddenChannels) graph
    { outChannels := config.outChannels }
  pure (hidden >>> act >>> hiddenDropout >>> output)

end nn

end TorchLean
