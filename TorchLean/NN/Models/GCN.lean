/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional.Graph

/-!
# Graph Convolutional Network Models

A GCN layer and a two-layer graph convolutional network (GCN) with graph-level mean pooling, each
written once from registered operators, in any interpreter. The types fix the end-to-end shapes.

## Message passing

A GCN layer aggregates neighbor features along the edges of a graph `g` (`nn.Graph`, an edge list)
with a weight on every edge, `Agg(g, w, H)_i = Σ_{k : j → i} w_k H_j`
(`nn.functional.propagate`). Over `ℝ` this is the product `A · H` with the weighted adjacency
`A = g.adjacency w` (`nn.functional.propagate_eq_matmul`), so one formula covers the common
conventions:

- unit weights sum the neighbors,
- the weights `1 / √(d̃ᵢ d̃ⱼ)` on the graph with self-loops (`nn.Graph.gcnWeights`) give the
  renormalized `D̃^{-1/2} (A + I) D̃^{-1/2}` of Kipf and Welling, Sec. 2.2,
- other weights give a weighted sum.

A GCN layer is `H' = A · (H · Wᵀ) + b`, with `H : (n×inDim)` the node features and
`W : (outDim×inDim)` and `b : outDim` the trainable parameters. `W` has the `[out, in]` layout of
`nn.Layer.linear`, the transpose of the paper's weight. It is eq. (2) of Kipf and Welling, Sec. 2,
entered by hand; the activation `σ` of that equation belongs to the model. The linear map comes
first and the propagation second, as in PyTorch Geometric's `GCNConv`, so the messages have
`outDim` features rather than `inDim`. Over `ℝ` the propagation is the product with the dense
weighted adjacency (`GCN.Layer.forward_real`), so the layer is `A · (H · Wᵀ) + b`; a binary
format rounds the two associations of `A · H · Wᵀ` differently, and the spec fixes this one. Eq. (2)
has no bias. We keep one because `GCNConv` adds it by default (`bias=True`), after the propagation.

The model is Kipf and Welling's two-layer model, eq. (9), `Â ReLU(Â X W₀) W₁`, with three changes
we made for a graph-level spec. Each layer adds a bias `b`. There's no softmax at the end. And a
mean over the nodes turns the node features into one vector per graph, where the paper
classifies nodes. Each layer reads its own graph and edge weights, which the caller passes.

References:

- Thomas N. Kipf and Max Welling, "Semi-Supervised Classification with Graph Convolutional
  Networks", ICLR 2017, arXiv:1609.02907, eq. (2) for the layer and eq. (9) for the two-layer
  model: https://arxiv.org/abs/1609.02907
- PyTorch Geometric, `torch_geometric.nn.GCNConv` for the layer (PyG docs:
  https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html)
  and `torch_geometric.nn.global_mean_pool` for the readout.

## Implementation status

`GCN.messagePassing` is the layer and `GCN.readout` the two-layer model, over any interpreter.
`GCN.Layer.forward` and `GCN.forward` run them in the pure interpreter on the tensors of a record.
`GCN.layer` and `GCN.sequential` (`TorchLean/NN/Models/GCN/Sequential.lean`) run the same two
functions as an `nn.Layer` and an `nn.Sequential` whose state is the record's tensors, each
layer's edge weights a non-trainable buffer, and `GCN.forwardState_sequential` proves that the
model at a record's tensors (`GCN.state`) evaluates to `GCN.forward`. No `[n, n]` tensor is built.
The graph attention layer of `nn` is `nn.gatConv` of `TorchLean.NN.Models.GAT`, and GraphSAGE is
`nn.sageConv` of `TorchLean.NN.Models.GraphSAGE`.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/-- The edge weights and the trainable parameters of one GCN layer on the graph `g`.

The edge weights sit in the record because some uses fix them per graph while others learn them (a
learned normalization, for example), and one record serves both.
-/
structure GCN.Layer {n : Nat} (g : nn.Graph n) (inDim outDim : Nat) (α : Type) [Storage α] where
  /-- The weight of each edge of `g`, `w_k` of edge `k` (for instance `nn.Graph.gcnWeights`). -/
  edgeWeight : Tensor α [g.count]
  /-- The weight matrix mapping input features to output features, in the `[out, in]` layout of
  `nn.Layer.linear`. -/
  weight : Tensor α [outDim, inDim]
  /-- The bias vector, broadcast across nodes. -/
  bias : Tensor α [outDim]

/-- A two-layer GCN for graphs with `n` nodes, the input layer on `g₁` and the output layer on `g₂`.

Each `GCN.Layer` holds its own edge weights next to `W` and `b`. The caller picks the
normalization and, for one fixed graph, passes the same graph and weights to both layers.
-/
structure GCN {n : Nat} (g₁ g₂ : nn.Graph n) (inDim hidDim outDim : Nat) (α : Type)
    [Storage α] where
  /-- First GCN layer: `inDim → hidDim`. -/
  inputLayer : GCN.Layer g₁ inDim hidDim α
  /-- Second GCN layer: `hidDim → outDim`. -/
  outputLayer : GCN.Layer g₂ hidDim outDim α

namespace GCN

variable {α : Type} [Storage α] [Context α] {n inDim hidDim outDim : Nat} {g g₁ g₂ : nn.Graph n}

/-- One GCN layer, `A · (X · Wᵀ) + b` with `A` the weighted adjacency of `g`, in any interpreter:
one `Op.linear` without bias at the leading shape `[n]` (the linear map at every node),
`nn.functional.propagate` of the result along `g` with the edge weights, and the bias added at
every node. Any normalization or self-loop convention belongs in the choice of `g` and the
weights. -/
def messagePassing {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] (g : nn.Graph n)
    (edgeWeight : Ops.Ref (m := m) (α := α) [g.count])
    (weight : Ops.Ref (m := m) (α := α) [outDim, inDim])
    (bias : Ops.Ref (m := m) (α := α) [outDim]) (x : Ops.Ref (m := m) (α := α) [n, inDim]) :
    m (Ops.Ref (m := m) (α := α) [n, outDim]) := do
  let transformed ← nn.functional.linear (m := m) (α := α) (leadingShape := [n]) x weight
  let propagated ← nn.functional.propagate (m := m) (α := α) g transformed (some edgeWeight)
  nn.functional.add (m := m) (α := α) propagated bias

/-- The two-layer GCN in any interpreter, on the edge weights, weight and bias of each layer and
the node features `x : n × inDim`:

1. `H₁ = ReLU(messagePassing g₁ a₁ W₁ b₁ X)`,
2. `H₂ = messagePassing g₂ a₂ W₂ b₂ H₁`,
3. `y = mean_nodes(H₂)`, `Op.mean` over the node axis: the sum over the nodes divided once by
   `n`, or by one for an empty graph.

```
X : (n × inDim)
   └─ layer₁ ─→ (n × hidDim) ─ ReLU ─→ H₁ : (n × hidDim)
                              └─ layer₂ ─→ H₂ : (n × outDim)
                                            └─ mean over nodes ─→ y : (outDim)
```
-/
def readout {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] (g₁ g₂ : nn.Graph n)
    (inputEdgeWeight : Ops.Ref (m := m) (α := α) [g₁.count])
    (inputWeight : Ops.Ref (m := m) (α := α) [hidDim, inDim])
    (inputBias : Ops.Ref (m := m) (α := α) [hidDim])
    (outputEdgeWeight : Ops.Ref (m := m) (α := α) [g₂.count])
    (outputWeight : Ops.Ref (m := m) (α := α) [outDim, hidDim])
    (outputBias : Ops.Ref (m := m) (α := α) [outDim]) (x : Ops.Ref (m := m) (α := α) [n, inDim]) :
    m (Ops.Ref (m := m) (α := α) [outDim]) := do
  let hidden ← Ops.apply (m := m) (α := α) (.relu (s := [n, hidDim]))
    (← messagePassing g₁ inputEdgeWeight inputWeight inputBias x, ())
  let output ← messagePassing g₂ outputEdgeWeight outputWeight outputBias hidden
  let mean ← Ops.apply (m := m) (α := α) (.mean (s := [n, outDim]) [⟨0, by simp⟩] false)
    (output, ())
  pure (Ops.Ref.cast (Shape.reduce_singleton [n, outDim] ⟨0, by simp⟩) mean)

/-- Forward pass of one GCN layer: `messagePassing` in the pure interpreter on the layer's
tensors. -/
def Layer.forward (layer : Layer g inDim outDim α) (x : Tensor α [n, inDim]) :
    Tensor α [n, outDim] :=
  messagePassing (m := Id) (α := α) g layer.edgeWeight layer.weight layer.bias x

/-- Over `ℝ`, one GCN layer is `A · (X · Wᵀ) + b` with `A = g.adjacency edgeWeight`, the dense
weighted adjacency of the edges, for every graph and all tensors of the layer
(`nn.functional.propagate_eq_matmul`). -/
theorem Layer.forward_real (layer : Layer g inDim outDim ℝ) (x : Tensor ℝ [n, inDim]) :
    layer.forward x = nn.functional.add (m := Id) (α := ℝ)
      (Tensor.matmul (g.adjacency layer.edgeWeight)
        (show Tensor ℝ [n, outDim] from
          nn.functional.linear (m := Id) (α := ℝ) (leadingShape := [n]) x layer.weight))
      layer.bias := by
  unfold Layer.forward messagePassing
  simp only [nn.functional.propagate_eq_matmul, Option.getD_some]
  rfl

/-- Forward pass of the two-layer GCN: `readout` in the pure interpreter on the record's tensors,
from node features `x : n × inDim` to a graph embedding of size `outDim`. -/
def forward (model : GCN g₁ g₂ inDim hidDim outDim α) (x : Tensor α [n, inDim]) :
    Tensor α [outDim] :=
  readout (m := Id) (α := α) g₁ g₂ model.inputLayer.edgeWeight model.inputLayer.weight
    model.inputLayer.bias model.outputLayer.edgeWeight model.outputLayer.weight
    model.outputLayer.bias x

end GCN

end TorchLean
