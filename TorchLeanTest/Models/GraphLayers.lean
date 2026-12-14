/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.GAT
public import TorchLean.NN.Models.GCN.Sequential
public import TorchLean.NN.Models.GraphSAGE
public import TorchLean.NN.Trainer
public import TorchLeanTest.Harness.Model
public import TorchLeanTest.Harness.Gradient

/-!
# Message passing along an edge list, on the CPU and on CUDA

The graph has six nodes and nine edges: a repeated edge `0 → 1`, a self-loop `2 → 2`, and node `5`
with no edge at all. Each check runs on a session of the device it is given; `runCUDA` runs them on
CUDA and compares every value and gradient with the CPU session's.

- `nn.functional.propagate` with integer weights and features, where every sum is exact: the value
  is the dense product `A · x` with `A[i, j]` the summed weights of the edges `j → i`, computed here
  by loops, bit for bit (both sums are exact, so their orders do not matter), the pullback to `x`
  is `Aᵀ · g` and the pullback to the weights is `⟨g[target k], x[source k]⟩` for edge `k`, also
  bit for bit. The same value without weights is `A · x` at unit weights. On CUDA no node of the
  tape has `n * n` entries or more.
- `nn.functional.segmentSoftmax` of edge scores `[9, 2]`: within `1e-12` of the softmax over each
  target's incoming edges computed here by loops; the weights of each target with incoming edges
  sum to one within `1e-12`.
- `nn.GATConv.forward` with two heads of three features on the graph: within `1e-12` of attention
  over each node's incoming edges computed by loops (scores `LeakyReLU(a_dstᵀ h_i + a_srcᵀ h_j)`,
  softmax over the incoming edges, weighted sum of the sources' projections), node `5` all zero.
  On CUDA no node of the tape has `heads * n * n` entries or more, the size of a dense attention.
- A graph isomorphism network layer (Xu et al., "How Powerful are Graph Neural Networks?", ICLR
  2019): `MLP((1 + ε) x_i + Σ_{j → i} x_j)` with
  `ε = 0` written from `propagate` without weights, trained full batch with Adam to output every
  node's in-degree plus one from the constant feature `1`. The loss must fall from above `1` to
  below `1e-4` in 300 steps.

- `nn.SAGEConv.forward` (GraphSAGE's mean aggregator) on the graph: within `1e-12` of
  `W_l · mean + b + W_r · x_i` by loops, the mean over each node's incoming edges and zero for
  node `5`.

`runCUDA` checks the first three on CUDA against the CPU within `1e-12` (binary64 on both), values
and every gradient, and GraphSAGE's value, and trains the network on CUDA.
-/

@[expose] public section

namespace TorchLeanTest.Models.GraphLayers
open TorchLean
open TorchLeanTest.Harness (expect assertApprox)
open TorchLeanTest.Harness.Gradient (assertTensorApprox)

/-- The edges `(source, target)` of the module docstring. -/
def edgeList : List (Nat × Nat) :=
  [(0, 1), (0, 1), (1, 0), (2, 2), (3, 2), (1, 3), (4, 3), (2, 4), (3, 0)]

/-- The graph of the module docstring. -/
def graph : nn.Graph 6 := nn.Graph.ofList 6 edgeList

/-- A tensor of `values` in row-major order, zero past their end. -/
def floats {s : Shape} (values : Array Float) : Tensor Float s :=
  Tensor.ofFlatFn fun i => values.getD i.val 0

/-- Distinct entries whose sums round. -/
def ramp (s : Shape) (offset : Float) : Tensor Float s :=
  Tensor.ofFlatFn fun i => Float.ofNat i.val * 0.37 + offset - Float.ofNat (i.val % 3) * 0.91

/-- The integer weights of the edges. -/
def weights : Tensor Float [graph.count] := floats #[2, -1, 3, 1, 4, -2, 1, 5, 2]

/-- The entries of a tensor, row-major. -/
def entries {s : Shape} (x : Tensor Float s) : Array Float := x.toArray

/-- The dense `A · x` of the weights `w` (`none`: unit weights) by loops, `x : [6, width]`. -/
def denseProduct (w : Option (Array Float)) (x : Array Float) (width : Nat) :
    Array Float := Id.run do
  let mut out := Array.replicate (6 * width) 0.0
  for h : k in [0:edgeList.length] do
    let (j, i) := edgeList[k]
    let wk := (w.map (·[k]!)).getD 1.0
    for c in [0:width] do
      out := out.modify (i * width + c) (· + wk * x[j * width + c]!)
  return out

/-- Whether no node of the session's tape holds `bound` entries or more. -/
def allBelow (session : Session Float) (bound : Nat) : IO Bool := do
  if session.options.isCUDA then
    return (← session.cudaTape).nodes.all fun node => Shape.size node.value.shape < bound
  else return true

/-- `propagate` with and without weights on `device`: the value, the pullbacks to `x` and to the
weights, bit for bit against the loops, and the tape bound on CUDA. Returns the value and the two
gradients of the weighted run. -/
def checkPropagate (device : Backend.Device) :
    IO (Tensor Float [6, 2] × Tensor Float [6, 2] × Tensor Float [graph.count]) := do
  let session ← Session.create (α := Float) { backend := .maintained device }
  let label := s!"propagate on {device.cliName}"
  let x : Tensor Float [6, 2] := floats #[1, -2, 3, 0, -1, 4, 2, 2, -3, 1, 5, -4]
  let seed : Tensor Float [6, 2] := floats #[1, 2, -1, 3, 0, 1, 2, -2, 1, 1, 3, 0]
  try
    let xRef ← session.input x (requiresGrad := true)
    let wRef ← session.input weights (requiresGrad := true)
    let yRef ← (nn.functional.propagate (m := SessionM Float) (α := Float) graph xRef (some wRef))
      session
    let y ← session.getValue yRef
    expect s!"{label}: value is not A · x"
      (entries y == denseProduct (some (entries weights)) (entries x) 2)
    expect s!"{label}: a node of n * n entries" (← allBelow session 36)
    let gradients ← session.backwardDenseAll yRef seed
    let dx ← Session.grad gradients xRef
    let dw ← Session.grad gradients wRef
    -- Aᵀ g: edge `j → i` sends `w g[i]` to row `j`.
    let mut expectedDx := Array.replicate 12 0.0
    let mut expectedDw := Array.replicate edgeList.length 0.0
    for h : k in [0:edgeList.length] do
      let (j, i) := edgeList[k]
      for c in [0:2] do
        let g := (entries seed)[i * 2 + c]!
        expectedDx := expectedDx.modify (j * 2 + c) (· + (entries weights)[k]! * g)
        expectedDw := expectedDw.modify k (· + g * (entries x)[j * 2 + c]!)
    expect s!"{label}: pullback to x is not Aᵀ g" (entries dx == expectedDx)
    expect s!"{label}: pullback to the weights" (entries dw == expectedDw)
    session.resetTape
    let xRef ← session.input x (requiresGrad := true)
    let unweighted ← (nn.functional.propagate (m := SessionM Float) (α := Float) graph xRef none)
      session
    expect s!"{label}: unweighted value is not A · x"
      (entries (← session.getValue unweighted) == denseProduct none (entries x) 2)
    pure (y, dx, dw)
  finally session.resetTape

/-- The softmax of `scores : [count, heads]` over each target's incoming edges, by loops. -/
def segmentSoftmaxLoops (scores : Array Float) (heads : Nat) : Array Float := Id.run do
  let count := edgeList.length
  let mut out := Array.replicate (count * heads) 0.0
  for h in [0:heads] do
    for i in [0:6] do
      let incoming := (List.range count).filter fun k => (edgeList[k]!).2 == i
      unless incoming.isEmpty do
        let top := incoming.foldl (fun m k => max m scores[k * heads + h]!) (-(1 / 0))
        let total := incoming.foldl (fun s k => s + Float.exp (scores[k * heads + h]! - top)) 0
        for k in incoming do
          out := out.set! (k * heads + h) (Float.exp (scores[k * heads + h]! - top) / total)
  return out

/-- Whether two arrays agree entrywise within `tol`. -/
def close (x y : Array Float) (tol : Float) : Bool :=
  x.size == y.size && (x.zip y).all fun (a, b) => Float.abs (a - b) ≤ tol

/-- `segmentSoftmax` on `device` against the loops; returns the value and the gradient of a
seed. -/
def checkSegmentSoftmax (device : Backend.Device) :
    IO (Tensor Float [graph.count, 2] × Tensor Float [graph.count, 2]) := do
  let session ← Session.create (α := Float) { backend := .maintained device }
  let label := s!"segmentSoftmax on {device.cliName}"
  let scores : Tensor Float [graph.count, 2] := ramp _ (-2.0)
  try
    let sRef ← session.input scores (requiresGrad := true)
    let yRef ← (nn.functional.segmentSoftmax (m := SessionM Float) (α := Float) graph sRef) session
    let y ← session.getValue yRef
    expect s!"{label}: not the softmax over the incoming edges"
      (close (entries y) (segmentSoftmaxLoops (entries scores) 2) 1e-12)
    let gradients ← session.backwardDenseAll yRef (ramp _ 0.5)
    pure (y, ← Session.grad gradients sRef)
  finally session.resetTape

/-- The attention of `GATConv.forward` (two heads of three features, slope `1/5`, no dropout) by
loops over the incoming edges. -/
def gatLoops (x weight source target : Array Float) : Array Float := Id.run do
  let (heads, width, inputs) := (2, 3, 4)
  let count := edgeList.length
  let proj := fun (i h c : Nat) => (List.range inputs).foldl
    (fun s f => s + weight[(h * width + c) * inputs + f]! * x[i * inputs + f]!) 0
  let score := fun (a : Array Float) (i h : Nat) => (List.range width).foldl
    (fun s c => s + proj i h c * a[h * width + c]!) 0
  let mut raw := Array.replicate (count * heads) 0.0
  for k in [0:count] do
    let (j, i) := edgeList[k]!
    for h in [0:heads] do
      let e := score target i h + score source j h
      raw := raw.set! (k * heads + h) (if e > 0 then e else e * 0.2)
  let alpha := segmentSoftmaxLoops raw heads
  let mut out := Array.replicate (6 * heads * width) 0.0
  for k in [0:count] do
    let (j, i) := edgeList[k]!
    for h in [0:heads] do
      for c in [0:width] do
        out := out.modify ((i * heads + h) * width + c) (· + alpha[k * heads + h]! * proj j h c)
  return out

/-- `GATConv.forward` on `device` against the loops, and the bound on the tape; returns the value
and the gradients with respect to the input and the three parameters. -/
def checkGAT (device : Backend.Device) :
    IO (Tensor Float [6, 2, 3] × Tensor Float [6, 4] × Tensor Float [6, 4] × Tensor Float [2, 3] ×
      Tensor Float [2, 3]) := do
  let session ← Session.create (α := Float) { backend := .maintained device }
  let label := s!"GATConv on {device.cliName}"
  let x : Tensor Float [6, 4] := ramp _ (-0.6)
  let weight : Tensor Float [2 * 3, 4] := ramp _ (-1.2)
  let source : Tensor Float [2, 3] := ramp _ (-0.3)
  let target : Tensor Float [2, 3] := ramp _ 0.2
  try
    let xRef ← session.input x (requiresGrad := true)
    let wRef ← session.input weight (requiresGrad := true)
    let sRef ← session.input source (requiresGrad := true)
    let tRef ← session.input target (requiresGrad := true)
    let yRef ← (nn.GATConv.forward (m := SessionM Float) (α := Float) wRef sRef tRef (1 / 5) graph
      none 0 true xRef) session
    let y ← session.getValue yRef
    expect s!"{label}: not attention over the incoming edges"
      (close (entries y) (gatLoops (entries x) (entries weight) (entries source) (entries target))
        1e-12)
    expect s!"{label}: a node of heads * n * n entries" (← allBelow session (2 * 6 * 6))
    let gradients ← session.backwardDenseAll yRef (ramp _ 0.1)
    pure (y, ← Session.grad gradients xRef, ← Session.grad gradients wRef,
      ← Session.grad gradients sRef, ← Session.grad gradients tRef)
  finally session.resetTape

/-- A graph isomorphism network layer with `ε = 0` and a two-layer MLP of `hidden` units:
`MLP(x_i + Σ_{j → i} x_j)` along `graph`, built from `propagate` without weights. -/
def gin {n width hidden : Nat} (graph : nn.Graph n) : nn.Layer [n, width] [n, 1] :=
  { kind := s!"GIN({n}, {width}, {hidden})"
    stateShapes := [[hidden, width], [hidden], [1, hidden], [1]]
    init := .cons (.scheme (.xavierUniform width hidden) 0) <| .cons (.scheme .zeros) <|
      .cons (.scheme (.xavierUniform hidden 1) 1) <| .cons (.scheme .zeros) .nil
    roles := .cons .trainable <| .cons .trainable <| .cons .trainable <| .cons .trainable .nil
    validateConfig := pure ()
    forward := fun _ {α} _ _ => fun {m} _ _ => fun w₁ b₁ w₂ b₂ x =>
      (show m (Ops.Ref (m := m) (α := α) [n, 1]) from do
        let neighbors ← nn.functional.propagate (m := m) (α := α) graph x none
        let total ← Ops.apply (m := m) (α := α) (.add (s := [n, width])) (x, neighbors, ())
        let hiddenUnits ← nn.functional.linear (m := m) (α := α) (leadingShape := [n]) total w₁
          (some b₁)
        let active ← Ops.apply (m := m) (α := α) (.relu (s := [n, hidden])) (hiddenUnits, ())
        nn.functional.linear (m := m) (α := α) (leadingShape := [n]) active w₂ (some b₂)) }

/-- Train `gin` on `device` to output each node's in-degree plus one from the feature `1`. -/
def checkGIN (device : Backend.Device) : IO Unit := do
  let degree := graph.inDegree
  let sample : Sample.Supervised Float [6, 1] [6, 1] :=
    { input := Tensor.ofFlatFn fun _ => 1
      target := Tensor.ofFlatFn fun i => (degree[i.val]! + 1).toFloat }
  let trainer := Trainer.create (nn.Sequential.fromLayer (gin (hidden := 8) graph))
    { objective := .mse, optimizer := optim.adam { lr := 0.05 }, precision := .binary64
      backend := .maintained device }
  let session ← trainer.open
  let (before, after) ← session.fullBatch #[sample] 300
  expect s!"GIN on {device.cliName}: loss {before} -> {after}" (before > 1 && after < 1e-4)

/-- `SAGEConv.forward` on `device`: within `1e-12` of `W_l · mean + b + W_r · x_i` by loops, the
mean over each node's incoming edges (the repeated edge twice, the self-loop once) and zero for a
node without incoming edges. Returns the value. -/
def checkSAGE (device : Backend.Device) : IO (Tensor Float [6, 3]) := do
  let session ← Session.create (α := Float) { backend := .maintained device }
  let x : Tensor Float [6, 2] := ramp _ 0.5
  let wl : Tensor Float [3, 2] := ramp _ (-0.25)
  let wr : Tensor Float [3, 2] := ramp _ 0.75
  let b : Tensor Float [3] := floats #[0.5, -1, 2]
  try
    let y ← session.getValue (← (nn.SAGEConv.forward (m := SessionM Float) (α := Float) graph
      (← session.input wl) (some (← session.input b)) (← session.input wr)
      (← session.input x)) session)
    let summed := denseProduct none (entries x) 2
    let mut expected := Array.replicate 18 0.0
    for i in [0:6] do
      let degree := (edgeList.filter (·.2 == i)).length
      for o in [0:3] do
        let mut value := (entries b)[o]!
        for c in [0:2] do
          let mean := summed[i * 2 + c]! / Float.ofNat (max 1 degree)
          value := value + (entries wl)[o * 2 + c]! * mean + (entries wr)[o * 2 + c]! *
            (entries x)[i * 2 + c]!
        expected := expected.set! (i * 3 + o) value
    expect s!"SAGEConv on {device.cliName}: {entries y} against {expected}"
      (close (entries y) expected 1e-12)
    pure y
  finally session.resetTape

/-- The checks on CUDA, each against the CPU session within `1e-12`, and the GIN training. -/
def runCUDA : IO Unit := do
  let near {s : Shape} (what : String) (x y : Tensor Float s) :=
    assertTensorApprox s!"graph layers on CUDA: {what}" x y (tol := 1e-12)
  let (y, dx, dw) ← checkPropagate .cuda
  let (y', dx', dw') ← checkPropagate .cpu
  near "propagate" y y'; near "propagate dx" dx dx'; near "propagate dw" dw dw'
  let (s, ds) ← checkSegmentSoftmax .cuda
  let (s', ds') ← checkSegmentSoftmax .cpu
  near "segmentSoftmax" s s'; near "segmentSoftmax gradient" ds ds'
  let (a, ax, aw, asrc, adst) ← checkGAT .cuda
  let (a', ax', aw', asrc', adst') ← checkGAT .cpu
  near "GAT" a a'; near "GAT dx" ax ax'; near "GAT dW" aw aw'
  near "GAT d(a_src)" asrc asrc'; near "GAT d(a_dst)" adst adst'
  checkGIN .cuda
  near "SAGEConv" (← checkSAGE .cuda) (← checkSAGE .cpu)
  IO.println "  graph layers on CUDA: propagate, segment softmax, GAT and GraphSAGE match the CPU, \
    GIN trains"

end TorchLeanTest.Models.GraphLayers
