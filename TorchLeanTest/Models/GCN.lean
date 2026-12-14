/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.GCN.Sequential
public import TorchLean.NN.Trainer
public import TorchLean.Tensor.Context.Rational
public import TorchLeanTest.Harness.Model

/-!
# The graph convolutional network in native `Float` against `ℚ`, and on a ring

The graphs are rings with a self-loop at every node, where Kipf and Welling's renormalized
adjacency `Â = D̃^{-1/2} (A + I) D̃^{-1/2}` has the weight `1/3` on every edge, since every node has
two neighbors.

`run.checkExact` takes `GCN.sequential` on the ring of five nodes, three input features, four hidden
and two outputs, with the output layer on the complete graph of five nodes (self-loops included)
with other weights, so that the test confirms that each layer uses its own graph and weights. Every
operation of the model is rational, and every entry of the fixture is a binary64 number but `1/3`,
which `Float` rounds. The mean squared error of the model on the CPU tape in native `Float` must be
within `1e-12` of the error of `GCN.forward` over `ℚ`, and its gradient with respect to the six
state tensors (the edge weights of both layers among them), the input and the target within `1e-12`
of the central differences over `ℚ` at the step `2^-60`. No first-layer value is within `2^-50` of
the ReLU kink, so along each coordinate the loss is quadratic on that step and the differences are
its derivatives exactly.

`run.checkNormalized` builds the same weights with the library's `nn.Graph.gcn` from the ring
without self-loops, on rings of three to nine nodes: every node must enter exactly the edges from
its two neighbors and from itself (`withSelfLoops` adds the self-loop), and every weight must be
the binary64 word of `s · s` with `s = 1 / √3` rounded once at each operation,
`d̃ᵢ^{-1/2} · d̃ⱼ^{-1/2}` at the in-degree three, which is two ulps (`2^-54`) above the rounded
`1/3`: `0.33333333333333343`.

`run.checkLearns` trains a graph classifier on the ring of eight nodes: two nodes are marked, and
the class says whether they are neighbors. The one input feature is `1` at the two marked nodes and
`-1` elsewhere. `Â` keeps the sum over the nodes, so while every unit of the first layer is linear
on its inputs, the output is the same for every pair, and a run that stays there ends at the prior,
the cross entropy `0.598` of two neighbors in seven. The first layer's biases start at zero and its
inputs `Â x` take both signs, so every unit with a nonzero weight starts with its kink inside the
range of its inputs. A mark in `{0, 1}` with a constant feature `1` leaves a unit linear on every
input when its two weights have the same sign, and from this model's weights that run ends at the
prior. Only the seven pairs through node `0` are trained, 300 full-batch Adam updates at the rate
`0.05` on the cross entropy in binary64, and the other twenty-one are held out. Every held-out pair
is a rotation of a trained one, `Â` commutes with the rotation of the nodes, and the trained pairs
at distances `1, 2, 3, 4` come in the proportions `2 : 2 : 2 : 1` of the held-out ones, so the
held-out loss is the training loss up to the rounding of the sums. The training loss must fall below
half of its initial value and below `0.05`, the held-out loss must be within `1e-12` relative of it,
every pair must be classified correctly, and the two edge-weight buffers must still be the ring's.
The run goes from `0.627` to `0.00199`.
-/

@[expose] public section

namespace TorchLeanTest.Models.GCN
open TorchLean
open TorchLeanTest.Harness (expect)
open TorchLeanTest.Harness.Model
open scoped TorchLean.RationalAlgebraic

/-- The ring of `n` nodes with a self-loop at every node: the edges `i - 1 → i`, `i → i` and
`i + 1 → i` (indices mod `n`) of each node in node order. -/
def ringGraph (n : Nat) : nn.Graph n :=
  nn.Graph.ofList n <| (List.range n).flatMap fun i =>
    [((i + n - 1) % n, i), (i, i), ((i + 1) % n, i)]

/-- The renormalized weight `1/3` on every edge of `ringGraph n`. -/
def ringWeights {α : Type} [Storage α] [Context α] (n : Nat) : Tensor α [(ringGraph n).count] :=
  Tensor.ofFn fun _ => ((1 / 3 : ℚ) : α)

/-- The ring of `n` nodes with Kipf and Welling's weights, `(A + I) / 3`. -/
def ring (n : Nat) : nn.WeightedGraph n := ⟨ringGraph n, ringWeights n⟩

/-- The complete graph of `n` nodes with self-loops: edge `k` runs from `k mod n` to `k / n`. -/
def complete (n : Nat) : nn.Graph n :=
  nn.Graph.ofList n <| (List.range (n * n)).map fun k => (k % n, k / n)

/-- The value `((37 k + phase) mod 101 - 50) / 64`. -/
def run.checkExact.exactPoint.pattern.patternValue (phase k : Nat) : ℚ :=
  ((((k * 37 + phase) % 101 : Nat) : ℚ) - 50) / 64

/-- The tensor whose row-major entry `k` is
`run.checkExact.exactPoint.pattern.patternValue phase k`. -/
def run.checkExact.exactPoint.pattern {α : Type} [Storage α] [Context α] {s : Shape} (phase : Nat) :
    Tensor α s :=
  Tensor.ofFlatFn fun k => ((pattern.patternValue phase k.val : ℚ) : α)

/-- The model of `run.checkExact`. -/
def model : nn.Sequential [5, 3] [2] :=
  TorchLean.GCN.sequential (ring 5) 3 4 2 (complete 5).unweighted

/-- The state of `model`, its input and its target. -/
abbrev exactShapes : List Shape := nn.Sequential.stateShapes model ++ [[5, 3], [2]]

/-- The mean squared error of `model`, over its state, its input and its target. -/
def run.checkExact.exactLoss : Program Float (exactShapes ++ []) Shape.scalar :=
  autograd.Model.program model autograd.Model.Loss.mse

/-- The record of `run.checkExact` at the entries `p`: the state in the order of `GCN.state`, the
15 edge weights of the ring, then the 25 of the complete graph. -/
def run.checkExact.exactAt.recordOf {α : Type} [Storage α] [Inhabited α] (p : Array α) :
    TorchLean.GCN (ringGraph 5) (complete 5) 3 4 2 α :=
  let cut {s : Shape} (start : Nat) : Tensor α s := Tensor.ofFlatFn fun k => p[start + k.val]!
  { inputLayer := { edgeWeight := cut 0, weight := cut 15, bias := cut 27 }
    outputLayer := { edgeWeight := cut 31, weight := cut 56, bias := cut 64 } }

/-- The point of `run.checkExact`: the input layer on `ring 5` and the output layer on the complete
graph with the edge weights of the pattern at 51, the weights and biases the patterns at 23, 30, 37
and 44, the input the pattern at 58 and the target the pattern at 65. -/
def run.checkExact.exactPoint {α : Type} [Storage α] [Context α] : TensorPack α exactShapes :=
  Pack.append
    (TorchLean.GCN.state (
      { inputLayer :=
          { edgeWeight := ringWeights 5, weight := exactPoint.pattern 23
            bias := exactPoint.pattern 30 }
        outputLayer :=
          { edgeWeight := exactPoint.pattern 51, weight := exactPoint.pattern 37
            bias := exactPoint.pattern 44 } } :
        TorchLean.GCN (ringGraph 5) (complete 5) 3 4 2 α))
    (.cons (exactPoint.pattern 58) (.cons (exactPoint.pattern 65) .nil))

/-- The entries of a pack, tensor after tensor, row-major. -/
def run.checkExact.entriesOf {α : Type} [Storage α] : {ss : List Shape} → TensorPack α ss → Array α
  | [], .nil => #[]
  | _ :: _, .cons t rest => t.toArray ++ entriesOf rest

/-- The first-layer values before the ReLU and the mean squared error of `GCN.forward` over `ℚ`
at the entries `p`, the input at entry `66` and the target at `81`. -/
def run.checkExact.exactAt (p : Array ℚ) : Array ℚ × ℚ :=
  let record := exactAt.recordOf p
  let x : Tensor ℚ [5, 3] := Tensor.ofFlatFn fun k => p[66 + k.val]!
  let y := (record.forward x).toArray
  let d₀ := y[0]! - p[81]!
  let d₁ := y[1]! - p[82]!
  ((record.inputLayer.forward x).toArray, (d₀ * d₀ + d₁ * d₁) / 2)

/-- The forward and gradient checks of the module docstring. -/
def run.checkExact : IO Unit := do
  let p := checkExact.entriesOf (checkExact.exactPoint (α := ℚ))
  let (before, exact) := checkExact.exactAt p
  expect s!"GCN: a first-layer value is within 2^-50 of the ReLU kink: {before}"
    (before.all fun v => 2 ^ 50 * |v| > 1)
  let module ← nn.ObjectiveModule.create (α := Float) (β := Unit) (stateShapes := exactShapes)
    (inputShapes := []) (loss := checkExact.exactLoss) (initState := checkExact.exactPoint)
  let (gradient, value) ← module.grad .nil .nil (value := true)
  let gradient := (TensorPack.bits gradient).map Float.ofBits
  let loss := value.item
  expect s!"GCN: loss {loss} in Float, {(exact : Float)} over ℚ"
    (Float.abs (loss - (exact : Float)) ≤ 1e-12)
  expect s!"GCN: {gradient.size} gradient entries for {p.size}" (gradient.size == p.size)
  let h : ℚ := 1 / 2 ^ 60
  for e in [0:p.size] do
    let along := fun (x : ℚ) => (checkExact.exactAt (p.set! e x)).2
    let slope := (along (p[e]! + h) - along (p[e]! - h)) / (2 * h)
    expect s!"GCN gradient entry {e}: {gradient[e]!} in Float, {(slope : Float)} over ℚ"
      (Float.abs (gradient[e]! - (slope : Float)) ≤ 1e-12)
  IO.println s!"  GCN: Float loss and gradient within 1e-12 of ℚ"

/-- The input of the marked pair `i, j` on the ring of eight nodes: `1` at the two marked nodes
and `-1` elsewhere. -/
def run.checkLearns.pairs.pairSample.marked (i j : Nat) : Tensor Float [8, 1] :=
  Tensor.ofFlatFn fun k => if k.val = i || k.val = j then 1 else -1

/-- Whether nodes `i` and `j` are neighbors on the ring of eight. -/
def run.checkLearns.pairs.pairSample.isNeighbor (i j : Nat) : Bool :=
  (j + 8 - i) % 8 == 1 || (i + 8 - j) % 8 == 1

/-- The sample of the pair `i, j`: the target `[1, 0]` for non-neighbors and `[0, 1]` for
neighbors. -/
def run.checkLearns.pairs.pairSample (i j : Nat) : Sample.Supervised Float [8, 1] [2] :=
  { input := pairSample.marked i j
    target := Tensor.ofFlatFn fun c => if (c.val == 1) == pairSample.isNeighbor i j then 1 else 0 }

/-- The samples of the pairs `i < j` of the ring of eight through node `0` (`trained`) or not. -/
def run.checkLearns.pairs (trained : Bool) : Array (Sample.Supervised Float [8, 1] [2]) :=
  (Array.range 8).flatMap fun i => (Array.range 8).filterMap fun j =>
    if i < j && (i == 0) == trained then some (pairs.pairSample i j) else none

/-- The classifier: `GCN.sequential` on the ring of eight nodes, one input feature, eight hidden
and two logits, with Adam at `0.05` on the cross entropy in binary64. -/
def run.checkLearns.classifier : TorchLean.Trainer [8, 1] [2] :=
  Trainer.create (TorchLean.GCN.sequential (ring 8) 1 8 2)
    { optimizer := optim.adam { lr := 0.05 }, objective := .crossEntropy 0
      precision := .binary64 }

/-- The training check of the module docstring. -/
def run.checkLearns : IO Unit := do
  let run ← trainSession checkLearns.classifier (checkLearns.pairs true) 300
    (heldOut := checkLearns.pairs false)
  expectLearned "GCN on marked pairs" run 300 0.05
  let heldOut := run.heldOut[2]!
  expect s!"GCN on marked pairs: held-out loss {heldOut}, training loss {run.after}"
    (Float.abs (heldOut - run.after) ≤ 1e-12 * max 1 run.after)
  expectClassified "GCN on marked pairs" run.session
    (checkLearns.pairs true ++ checkLearns.pairs false)
  let state := ((← run.session.state).bits).map Float.ofBits
  let ringEntries := (ringWeights 8 : Tensor Float [(ringGraph 8).count]).toArray
  expect "GCN on marked pairs: training changed an edge-weight buffer"
    (state.extract 0 24 == ringEntries && state.extract 40 64 == ringEntries)

/-- The normalized-weight check of the module docstring. -/
def run.checkNormalized : IO Unit := do
  for n in [3:10] do
    let plain : nn.Graph n := nn.Graph.ofList n <| (List.range n).flatMap fun i =>
      [((i + n - 1) % n, i), ((i + 1) % n, i)]
    let normalized := nn.Graph.gcn plain
    let edges := (List.finRange normalized.graph.count).map normalized.graph.edge
    for i in List.finRange n do
      let sources := (edges.filter (·.2 == i)).map (·.1.val)
      expect s!"nn.Graph.gcn on the ring of {n}: node {i} enters the edges from {sources}"
        (sources.mergeSort == [(i.val + n - 1) % n, i.val, (i.val + 1) % n].mergeSort)
    let s : Float := 1 / Float.sqrt 3
    for w in normalized.weight.toArray do
      expect s!"nn.Graph.gcn on the ring of {n}: weight {w}, not {s * s}"
        (w.toBits == (s * s).toBits && Float.abs (w - 1 / 3) ≤ 2 * Float.scaleB 1 (-54))

/-- The checks of the module docstring. -/
def run : IO Unit := do
  run.checkExact
  run.checkNormalized
  run.checkLearns

end TorchLeanTest.Models.GCN
