/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.GCN
public import TorchLean.NN.Sequential

/-!
# The GCN spec as a sequential model

`GCN.layer graph inDim outDim` is `GCN.messagePassing` as an `nn.Layer` on the node features
`[n, inDim]`, along the edges of `graph.graph`. Its state is the three tensors of a `GCN.Layer`: the
edge weights, a non-trainable buffer that starts at `graph.weight`, the weight `[outDim, inDim]`
(Xavier uniform under the seed) and the bias `[outDim]` (zero).

`GCN.sequential graph inDim hidDim outDim` is `GCN.readout` as an `nn.Sequential` of one layer.
Its state is the six tensors of a `GCN` record in the order of `GCN.state`: those of
`GCN.layer graph inDim hidDim` (weight seed 0), then those of
`GCN.layer outputGraph hidDim outDim` (weight seed 1), where `outputGraph` is `graph` unless
given. The buffers keep each layer's edge weights fixed while the weights and biases train.

`GCN.forwardState_sequential` proves that the model at the record's tensors evaluates to
`GCN.forward`, in every mode, for every node count and every graph. The builder's check rejects a
graph with no nodes and zero widths; the spec is total there, the mean over no nodes being the
empty sum divided by one.
-/

@[expose] public section

namespace TorchLean.GCN

open TorchLean.Tensor

/-- `GCN.messagePassing` along `graph.graph` as an `nn.Layer`: the edge weights are a
non-trainable buffer that starts at `graph.weight`, the weight `[outDim, inDim]` is Xavier uniform
under `weightSeed` and the bias starts at zero. -/
def layer {n : Nat} (graph : nn.WeightedGraph n) (inDim outDim : Nat)
    (weightSeed : Nat := 0) : nn.Layer [n, inDim] [n, outDim] :=
  { kind := s!"GCNLayer({n}, {inDim}, {outDim}, edges={graph.graph.count})"
    stateShapes := [[graph.graph.count], [outDim, inDim], [outDim]]
    init := .cons (.tensor graph.weight)
      (.cons (.scheme (.xavierUniform inDim outDim) weightSeed) (.cons (.scheme .zeros) .nil))
    roles := .cons .buffer <| .cons .trainable <| .cons .trainable .nil
    validateConfig := do
      if n = 0 then
        throw "GCN: the graph must have at least one node"
      if inDim = 0 then
        throw "GCN: input width must be positive"
      if outDim = 0 then
        throw "GCN: output width must be positive"
    forward := fun _ {α} _ _ => fun {m} _ _ => fun a w b x =>
      (show m (Ops.Ref (m := m) (α := α) [n, outDim]) from messagePassing graph.graph a w b x) }

/-- `GCN.readout` on `graph` for the input layer and `outputGraph` (by default the same weighted
graph) for the output layer, as an `nn.Sequential` of one layer whose state, checks and
initialization are those of `layer graph inDim hidDim 0` followed by those of
`layer outputGraph hidDim outDim 1`. -/
def sequential {n : Nat} (graph : nn.WeightedGraph n) (inDim hidDim outDim : Nat)
    (outputGraph : nn.WeightedGraph n := graph) : nn.Sequential [n, inDim] [outDim] :=
  let inputLayer := layer graph inDim hidDim 0
  let outputLayer := layer outputGraph hidDim outDim 1
  nn.Sequential.fromLayer
    { kind := s!"GCN({n}, {inDim}, {hidDim}, {outDim})"
      stateShapes := [[graph.graph.count], [hidDim, inDim], [hidDim],
        [outputGraph.graph.count], [outDim, hidDim], [outDim]]
      init := inputLayer.init.append outputLayer.init
      roles := inputLayer.roles.append outputLayer.roles
      validateConfig := do
        inputLayer.validateConfig
        outputLayer.validateConfig
      forward := fun _ {α} _ _ => fun {m} _ _ => fun a₁ w₁ b₁ a₂ w₂ b₂ x =>
        (show m (Ops.Ref (m := m) (α := α) [outDim]) from
          readout graph.graph outputGraph.graph a₁ w₁ b₁ a₂ w₂ b₂ x) }

variable {α : Type} [Storage α] [Context α] {n inDim hidDim outDim : Nat} {g₁ g₂ : nn.Graph n}

/-- The tensors of `model` as the state of `sequential`: the edge weights, weight and bias of the
input layer, then those of the output layer. -/
def state (model : GCN g₁ g₂ inDim hidDim outDim α) :
    TensorPack α [[g₁.count], [hidDim, inDim], [hidDim], [g₂.count], [outDim, hidDim],
      [outDim]] :=
  .cons model.inputLayer.edgeWeight (.cons model.inputLayer.weight
    (.cons model.inputLayer.bias (.cons model.outputLayer.edgeWeight
      (.cons model.outputLayer.weight (.cons model.outputLayer.bias .nil)))))

/-- `sequential` at the tensors of a record on the graphs of `graph` and `outputGraph` evaluates
to the spec `GCN.forward`, whatever edge weights initialize its buffers and in every mode. -/
theorem forwardState_sequential (graph outputGraph : nn.WeightedGraph n) (mode : nn.Mode)
    (model : GCN graph.graph outputGraph.graph inDim hidDim outDim α) (x : Tensor α [n, inDim]) :
    nn.Sequential.forwardState (m := Id)
      (sequential graph inDim hidDim outDim outputGraph) mode (state model) x =
    model.forward x := by
  cases mode <;> rfl

end TorchLean.GCN
