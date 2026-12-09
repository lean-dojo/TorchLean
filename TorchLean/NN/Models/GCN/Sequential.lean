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

`GCN.layer adjacency inDim outDim` is `GCN.messagePassing` as an `nn.Layer` on the node features
`[n, inDim]`. Its state is the three tensors of a `GCN.Layer`: the adjacency operator, a
non-trainable buffer that starts at `adjacency`, the weight `[outDim, inDim]` (Xavier uniform under
the seed) and the bias `[outDim]` (zero).

`GCN.sequential adjacency inDim hidDim outDim` is `GCN.readout` as an `nn.Sequential` of one layer.
Its state is the six tensors of a `GCN n inDim hidDim outDim` in the order of `GCN.state`: those of
`GCN.layer adjacency inDim hidDim` (weight seed 0), then those of
`GCN.layer outputAdjacency hidDim outDim` (weight seed 1), where `outputAdjacency` is `adjacency`
unless given. The buffers keep each layer's graph fixed while the weights and biases train.

`GCN.forwardState_sequential` proves that the model at the record's tensors evaluates to
`GCN.forward`, in every mode and for every node count. The builder's check rejects a graph with no
nodes and zero widths; the spec is total there, the mean over no nodes being the empty sum divided
by one.
-/

@[expose] public section

namespace TorchLean.GCN

open TorchLean.Tensor

/-- `GCN.messagePassing` as an `nn.Layer`: the adjacency operator is a non-trainable buffer that
starts at `adjacency`, the weight `[outDim, inDim]` is Xavier uniform under `weightSeed` and the
bias starts at zero. -/
def layer {n : Nat} (adjacency : Tensor Float [n, n]) (inDim outDim : Nat)
    (weightSeed : Nat := 0) : nn.Layer [n, inDim] [n, outDim] :=
  { kind := s!"GCNLayer({n}, {inDim}, {outDim})"
    stateShapes := [[n, n], [outDim, inDim], [outDim]]
    init := .cons (.tensor adjacency)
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
      (show m (Ops.Ref (m := m) (α := α) [n, outDim]) from messagePassing a w b x) }

/-- `GCN.readout` on the graph `adjacency` for the input layer and `outputAdjacency` (by default
the same graph) for the output layer, as an `nn.Sequential` of one layer whose state, checks and
initialization are those of `layer adjacency inDim hidDim 0` followed by those of
`layer outputAdjacency hidDim outDim 1`. -/
def sequential {n : Nat} (adjacency : Tensor Float [n, n]) (inDim hidDim outDim : Nat)
    (outputAdjacency : Tensor Float [n, n] := adjacency) : nn.Sequential [n, inDim] [outDim] :=
  let inputLayer := layer adjacency inDim hidDim 0
  let outputLayer := layer outputAdjacency hidDim outDim 1
  nn.Sequential.fromLayer
    { kind := s!"GCN({n}, {inDim}, {hidDim}, {outDim})"
      stateShapes := [[n, n], [hidDim, inDim], [hidDim], [n, n], [outDim, hidDim], [outDim]]
      init := inputLayer.init.append outputLayer.init
      roles := inputLayer.roles.append outputLayer.roles
      validateConfig := do
        inputLayer.validateConfig
        outputLayer.validateConfig
      forward := fun _ {α} _ _ => fun {m} _ _ => fun a₁ w₁ b₁ a₂ w₂ b₂ x =>
        (show m (Ops.Ref (m := m) (α := α) [outDim]) from readout a₁ w₁ b₁ a₂ w₂ b₂ x) }

variable {α : Type} [Storage α] [Context α] {n inDim hidDim outDim : Nat}

/-- The tensors of `model` as the state of `sequential`: the adjacency, weight and bias of the
input layer, then those of the output layer. -/
def state (model : GCN n inDim hidDim outDim α) :
    TensorPack α [[n, n], [hidDim, inDim], [hidDim], [n, n], [outDim, hidDim], [outDim]] :=
  .cons model.inputLayer.adjacency (.cons model.inputLayer.weight (.cons model.inputLayer.bias
    (.cons model.outputLayer.adjacency (.cons model.outputLayer.weight
      (.cons model.outputLayer.bias .nil)))))

/-- `sequential` at the tensors of a record evaluates to the spec `GCN.forward`, whatever graphs
initialize its buffers and in every mode. -/
theorem forwardState_sequential (adjacency outputAdjacency : Tensor Float [n, n])
    (mode : nn.Mode) (model : GCN n inDim hidDim outDim α) (x : Tensor α [n, inDim]) :
    nn.Sequential.forwardState (m := Id)
      (sequential adjacency inDim hidDim outDim outputAdjacency) mode (state model) x =
    model.forward x := by
  cases mode <;> rfl

end TorchLean.GCN
