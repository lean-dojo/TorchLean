/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Ops.Pure

/-!
# Graph Convolutional Network Models

A GCN layer and a two-layer graph convolutional network (GCN) with graph-level mean pooling, each
written once from registered operators, in any interpreter. The types fix the end-to-end shapes.

## Message passing

Most GNN layers aggregate neighbor features along the graph structure and then may apply a learned
transformation and a nonlinearity. The aggregation here is a product with a matrix `A : (n×n)`,
`Agg(A, H) = A · H`. One formula covers the common conventions:

- if `A` is the raw adjacency, the layer sums neighbors,
- if `A` is normalized (e.g. `D^{-1/2} (A + I) D^{-1/2}`), it applies the "GCN normalization",
- if `A` includes edge weights, it takes a weighted sum.

A GCN layer is `H' = (A · H) · Wᵀ + b`, with `A : (n×n)` an adjacency-like matrix,
`H : (n×inDim)` the node features, and `W : (outDim×inDim)` and `b : outDim` the trainable
parameters. `W` has the `[out, in]` layout of `nn.Layer.linear`, the transpose of the paper's
weight, so each row of `A · H` goes through the affine map of `Op.linear`. It is eq. (2) of Kipf
and Welling, Sec. 2, entered by hand. The activation `σ` of that equation belongs to the model, and
the renormalized `D̃^{-1/2} (A + I) D̃^{-1/2}` of Sec. 2.2 is something the caller passes as `A`.
Eq. (2) has no bias. We keep one because PyTorch Geometric's `GCNConv` adds it by default
(`bias=True`). The product is `(A · X) · Wᵀ`. Over the reals that equals `A · (X · Wᵀ)`, but the
two associations can round differently in a binary format, and the spec fixes the first.

The model is Kipf and Welling's two-layer model, eq. (9), `Â ReLU(Â X W₀) W₁`, with three changes
we made for a graph-level spec. Each layer adds a bias `b`. There's no softmax at the end. And a
mean over the nodes turns the node features into one vector per graph, where the paper
classifies nodes. Each layer reads its own `A`, which the caller passes.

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
adjacency a non-trainable buffer, and `GCN.forwardState_sequential` proves that the model at a
record's tensors (`GCN.state`) evaluates to `GCN.forward`. The graph attention layer of `nn` is
`nn.gatConv` of `TorchLean.NN.Models.GAT`.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/-- The adjacency operator and the trainable parameters of one GCN layer.

`A` sits in the record because some uses fix it per graph while others learn it (a learned
normalization, for example), and one record serves both.
-/
structure GCN.Layer (n inDim outDim : Nat) (α : Type) [Storage α] where
  /-- The (possibly normalized) adjacency operator acting on the `n` nodes. -/
  adjacency : Tensor α [n, n]
  /-- The weight matrix mapping input features to output features, in the `[out, in]` layout of
  `nn.Layer.linear`. -/
  weight : Tensor α [outDim, inDim]
  /-- The bias vector, broadcast across nodes. -/
  bias : Tensor α [outDim]

/-- A two-layer GCN for graphs with `n` nodes.

Each `GCN.Layer` holds its own adjacency operator `A` next to `W` and `b`. The caller picks the
normalization and, for one fixed graph, passes the same `A` to both layers.
-/
structure GCN (n inDim hidDim outDim : Nat) (α : Type) [Storage α] where
  /-- First GCN layer: `inDim → hidDim`. -/
  inputLayer : GCN.Layer n inDim hidDim α
  /-- Second GCN layer: `hidDim → outDim`. -/
  outputLayer : GCN.Layer n hidDim outDim α

namespace GCN

variable {α : Type} [Storage α] [Context α] {n inDim hidDim outDim : Nat}

/-- One GCN layer, `(A · X) · Wᵀ + b`, in any interpreter: `Op.matmul` for `A · X`, then one
`Op.linear` at the leading shape `[n]`, the affine map of `nn.Layer.linear` at every node. Any
normalization or self-loop convention belongs in the choice of `A`. -/
def messagePassing {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (adjacency : Ops.Ref (m := m) (α := α) [n, n])
    (weight : Ops.Ref (m := m) (α := α) [outDim, inDim])
    (bias : Ops.Ref (m := m) (α := α) [outDim]) (x : Ops.Ref (m := m) (α := α) [n, inDim]) :
    m (Ops.Ref (m := m) (α := α) [n, outDim]) := do
  let ax ← Ops.apply (m := m) (α := α)
      (.matmul (batchA := .scalar) (batchB := .scalar) (batch := .scalar) (m := n)
        (n := n) (p := inDim) false false (fun h => nomatch h) (fun h => nomatch h)
        Shape.BroadcastTo.proof Shape.BroadcastTo.proof) (adjacency, x, ())
  Ops.apply (m := m) (α := α) (.linear (lead := [n]) (inDim := inDim) (outDim := outDim))
    (weight, bias, ax, ())

/-- The two-layer GCN in any interpreter, on the adjacency, weight and bias of each layer and the
node features `x : n × inDim`:

1. `H₁ = ReLU(messagePassing A₁ W₁ b₁ X)`,
2. `H₂ = messagePassing A₂ W₂ b₂ H₁`,
3. `y = mean_nodes(H₂)`, `Op.mean` over the node axis: the sum over the nodes divided once by
   `n`, or by one for an empty graph.

```
X : (n × inDim)
   └─ layer₁ ─→ (n × hidDim) ─ ReLU ─→ H₁ : (n × hidDim)
                              └─ layer₂ ─→ H₂ : (n × outDim)
                                            └─ mean over nodes ─→ y : (outDim)
```
-/
def readout {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (inputAdjacency : Ops.Ref (m := m) (α := α) [n, n])
    (inputWeight : Ops.Ref (m := m) (α := α) [hidDim, inDim])
    (inputBias : Ops.Ref (m := m) (α := α) [hidDim])
    (outputAdjacency : Ops.Ref (m := m) (α := α) [n, n])
    (outputWeight : Ops.Ref (m := m) (α := α) [outDim, hidDim])
    (outputBias : Ops.Ref (m := m) (α := α) [outDim]) (x : Ops.Ref (m := m) (α := α) [n, inDim]) :
    m (Ops.Ref (m := m) (α := α) [outDim]) := do
  let hidden ← Ops.apply (m := m) (α := α) (.relu (s := [n, hidDim]))
    (← messagePassing inputAdjacency inputWeight inputBias x, ())
  let output ← messagePassing outputAdjacency outputWeight outputBias hidden
  let mean ← Ops.apply (m := m) (α := α) (.mean (s := [n, outDim]) [⟨0, by simp⟩] false)
    (output, ())
  pure (Ops.Ref.cast (Shape.reduce_singleton [n, outDim] ⟨0, by simp⟩) mean)

/-- Forward pass of one GCN layer: `messagePassing` in the pure interpreter on the layer's
tensors. -/
def Layer.forward (layer : Layer n inDim outDim α) (x : Tensor α [n, inDim]) :
    Tensor α [n, outDim] :=
  messagePassing (m := Id) layer.adjacency layer.weight layer.bias x

/-- Forward pass of the two-layer GCN: `readout` in the pure interpreter on the record's tensors,
from node features `x : n × inDim` to a graph embedding of size `outDim`. -/
def forward (model : GCN n inDim hidDim outDim α) (x : Tensor α [n, inDim]) : Tensor α [outDim] :=
  readout (m := Id) model.inputLayer.adjacency model.inputLayer.weight model.inputLayer.bias
    model.outputLayer.adjacency model.outputLayer.weight model.outputLayer.bias x

end GCN

end TorchLean
