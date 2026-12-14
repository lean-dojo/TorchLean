/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional
public import TorchLean.NN.Op.Select
public import TorchLean.NN.Ops.Pure

/-!
# Message passing along an edge list

A graph on `n` nodes is a list of directed edges (`nn.Graph`, PyTorch Geometric's `edge_index`:
edge `k` runs from `source k` to `target k`). Every graph layer of the library propagates node
features along it with the operators of this module, so no `[n, n]` tensor is ever built:

- `gatherRows x index` reads one row of `x : [n, k]` per edge (`Op.embedding`), and
  `scatterRows reduce base index updates` folds one row per edge into its node's row of `base`
  (`Op.scatter` along the node axis, from the base): a sum, or the IEEE maximum or minimum.
- `propagate g x weight?` is `Σ_{k : target k = i} w_k · x[source k]` at every node `i`: the source
  rows gathered, scaled by the edge weights when given, and added into a zero tensor at their
  targets. It is PyTorch Geometric's `propagate` with `aggr="add"` (`index_add_` / `scatter_add`,
  JAX's `segment_sum`). Its pullback is that of the three operators: the cotangent rows gathered at
  the targets, scaled, and added at the sources; the weights receive the row sums of their
  messages' cotangents.
- `segmentSoftmax g scores` normalizes edge scores `[count, k]` over the incoming edges of each
  target, column by column: `exp (s - m[target]) / Σ exp (s - m[target])`, with `m` the maximum
  over the incoming edges (`scatterRows` by maximum from `-∞`), detached as in PyTorch Geometric's
  `softmax`, which leaves the value and the gradient unchanged over `ℝ` and keeps every exponent
  at most zero.

`propagate_eq_matmul` proves, over `ℝ`, for every node count, every edge list, every weight vector
and every row width, that the pure `propagate` is the matrix product `adjacency g w · x` with the
dense weighted adjacency (`[i, j]` the sum of the weights of the edges `j → i`), so the dense GCN
formula of Kipf and Welling is a corollary. In a binary format the sum at a node adds its incoming
edges in edge order, starting from `+0`, where the dense product adds all `n` columns.

All entries run on the device on the CUDA tape: the row gather and the sum scatter through the
outer-sum positions of the edge indices, and the maximum scatter through
`Buffer.scatterExtremumOuter`. The host uploads one index per edge per call.

References: M. Fey and J. E. Lenssen, "Fast Graph Representation Learning with PyTorch Geometric",
ICLR 2019 Workshop, `MessagePassing` and `torch_geometric.utils.softmax`.
-/

@[expose] public section

namespace TorchLean
namespace nn

open TorchLean.Tensor

/-- A directed graph on `n` nodes as a list of `count` edges: edge `k` runs from `source k` to
`target k`, so that node `target k` reads node `source k`. These are the two rows of PyTorch
Geometric's `edge_index`. Repeated edges count once each, and self-loops are edges like any
other. -/
structure Graph (n : Nat) where
  /-- The number of edges. -/
  count : Nat
  /-- The node each edge leaves. -/
  source : Tensor (Fin n) [count]
  /-- The node each edge enters. -/
  target : Tensor (Fin n) [count]

namespace Graph

variable {n : Nat}

/-- The graph of the edges `(source, target)` in order. -/
def ofEdges (n : Nat) (edges : Array (Fin n × Fin n)) : Graph n where
  count := edges.size
  source := Tensor.ofFn fun k => edges[k].1
  target := Tensor.ofFn fun k => edges[k].2

/-- The graph of the pairs `(source, target)` of `edges` that lie below `n`, in order; a pair with
a component at or above `n` is left out. Each undirected edge is listed both ways by the caller. -/
def ofList (n : Nat) (edges : List (Nat × Nat)) : Graph n :=
  ofEdges n <| edges.toArray.filterMap fun (j, i) =>
    if h : j < n ∧ i < n then some (⟨j, h.1⟩, ⟨i, h.2⟩) else none

/-- The graph of a Boolean adjacency matrix: an edge from `j` to `i` for every entry `[i, j]` that
is `true` (node `i` reads node `j`), in row-major order of `(i, j)`, so each pair is an edge at
most once and self-loops are the diagonal's `true` entries. This is the mask graph layers took
before they took edge lists; `adjacency_ofAdjacency` proves that the weighted adjacency of the
graph at unit weights is the mask as zeros and ones. -/
def ofAdjacency (mask : Tensor Bool [n, n]) : Graph n :=
  ofEdges n ((List.finRange n).flatMap fun i =>
    (List.finRange n).filterMap fun j => if mask.get2 i j then some (j, i) else none).toArray

/-- Edge `k` as `(source, target)`. -/
def edge (g : Graph n) (k : Fin g.count) : Fin n × Fin n :=
  (g.source.getScalar k, g.target.getScalar k)

/-- The edges in order. -/
def edges (g : Graph n) : Array (Fin n × Fin n) :=
  Array.ofFn g.edge

/-- The number of edges entering each node. -/
def inDegree (g : Graph n) : Array Nat :=
  g.edges.foldl (fun degrees (_, i) => degrees.modify i.val (· + 1)) (Array.replicate n 0)

/-- The graph without its self-loops, then one self-loop at every node in node order: the edges of
PyTorch Geometric's `add_self_loops(remove_self_loops(edge_index))`. -/
def withSelfLoops (g : Graph n) : Graph n :=
  ofEdges n <| (g.edges.filter fun (j, i) => j ≠ i) ++ Array.ofFn fun i => (i, i)

/-- The dense weighted adjacency of the edges: entry `[i, j]` is the sum of the weights of the
edges from `j` to `i`, the matrix that `propagate` multiplies by (`propagate_eq_matmul`). -/
noncomputable def adjacency (g : Graph n) (weight : Tensor ℝ [g.count]) : Tensor ℝ [n, n] :=
  Tensor.ofCoordFn fun c =>
    ∑ k : Fin g.count, if g.target.getScalar k = c.1 ∧ g.source.getScalar k = c.2.1 then
      weight.getScalar k else 0

private theorem sum_ite_getElem_eq_count {β : Type} [DecidableEq β] (l : List β) (a : β) :
    (∑ k : Fin l.length, if l[(k : Nat)] = a then (1 : ℝ) else 0) = l.count a := by
  induction l with
  | nil => simp
  | cons x l ih =>
    change (∑ k : Fin (l.length + 1), if (x :: l)[k.val] = a then (1 : ℝ) else 0) = _
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, List.getElem_cons_zero, Fin.val_succ, List.getElem_cons_succ, ih,
      List.count_cons, beq_iff_eq]
    by_cases h : x = a <;> simp [h, add_comm]

/-- At unit weights, entry `[i, j]` of the weighted adjacency of the graph of `edges` is the number
of times the edge `(j, i)` occurs in `edges`. -/
theorem adjacency_ofEdges (edges : Array (Fin n × Fin n)) (i j : Fin n) :
    ((ofEdges n edges).adjacency (Tensor.full _ 1)).get2 i j = edges.count (j, i) := by
  obtain ⟨l⟩ := edges
  rw [List.count_toArray, ← sum_ite_getElem_eq_count]
  simp only [Graph.adjacency, ofEdges, Tensor.get2, Tensor.get_ofCoordFn, Tensor.getScalar_ofFn]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Tensor.getScalar_full]
  by_cases h : l[k.val] = (j, i)
  · rw [ite_eq_left ⟨congrArg Prod.snd h, congrArg Prod.fst h⟩, ite_eq_left h]
  · rw [ite_eq_right fun e => h (Prod.ext e.2 e.1), ite_eq_right h]

/-- The graph of a Boolean adjacency matrix has, at unit weights, that matrix as its weighted
adjacency: `1` where the mask is `true`, `0` elsewhere, for every node count and every mask. -/
theorem adjacency_ofAdjacency (mask : Tensor Bool [n, n]) (i j : Fin n) :
    ((ofAdjacency mask).adjacency (Tensor.full _ 1)).get2 i j =
      if mask.get2 i j then 1 else 0 := by
  let edges := (List.finRange n).flatMap fun i =>
    (List.finRange n).filterMap fun j => if mask.get2 i j then some (j, i) else none
  have nodup : edges.Nodup := by
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => (List.nodup_finRange n).filterMap fun j j' b hb hb' => ?_,
      (List.nodup_finRange n).pairwise_of_forall_ne fun i _ i' _ hne => ?_⟩
    · split_ifs at hb hb'
      · simp only [Option.mem_def, Option.some.injEq] at hb hb'
        subst hb
        simp only [Prod.mk.injEq] at hb'
        exact hb'.1.symm
      all_goals simp at hb hb'
    · simp only [Function.onFun, List.disjoint_left, List.mem_filterMap, List.mem_finRange,
        true_and]
      rintro b ⟨j, hj⟩ ⟨j', hj'⟩
      split_ifs at hj hj'
      simp only [Option.some.injEq] at hj hj'
      subst hj
      simp only [Prod.mk.injEq] at hj'
      exact hne hj'.2.symm
  have mem : (j, i) ∈ edges ↔ mask.get2 i j = true := by
    simp only [edges, List.mem_flatMap, List.mem_filterMap, List.mem_finRange, true_and]
    constructor
    · rintro ⟨i', j', h⟩
      split_ifs at h with hm
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact hm
    · exact fun hm => ⟨i, j, by rw [ite_eq_left hm]⟩
  rw [ofAdjacency, adjacency_ofEdges, List.count_toArray]
  by_cases hm : mask.get2 i j = true
  · rw [ite_eq_left hm, List.count_eq_one_of_mem nodup (mem.mpr hm), Nat.cast_one]
  · rw [ite_eq_right hm, List.count_eq_zero.mpr (fun h => hm (mem.mp h)), Nat.cast_zero]

/-- Kipf and Welling's renormalized weights `D̃^{-1/2} (A + I) D̃^{-1/2}` on the edges of `g` with
self-loops (`withSelfLoops`), `D̃` the in-degree with the self-loop: edge `j → i` has weight
`1 / √(d̃ᵢ d̃ⱼ)`, PyTorch Geometric's `gcn_norm` at unit edge weights, computed once on the host
as `d̃ᵢ^{-1/2} · d̃ⱼ^{-1/2}` in binary64. The weights are for `withSelfLoops g`. -/
def gcnWeights (g : Graph n) : Tensor Float [g.withSelfLoops.count] :=
  let loops := g.withSelfLoops
  let degree := loops.inDegree
  let scale := fun (i : Fin n) => 1 / (degree[i.val]!.toFloat).sqrt
  Tensor.ofFn fun k => scale (loops.source.getScalar k) * scale (loops.target.getScalar k)

end Graph

/-- A graph with a host weight on each edge, the fixed data of a propagation layer (GCN's
normalized adjacency, a mean's `1 / in-degree`, an edge-weighted graph). -/
structure WeightedGraph (n : Nat) where
  /-- The edges. -/
  graph : Graph n
  /-- The weight of each edge. -/
  weight : Tensor Float [graph.count]

namespace Graph

variable {n : Nat}

/-- The edges of `g` with unit weights. -/
def unweighted (g : Graph n) : WeightedGraph n :=
  ⟨g, Tensor.ofFn fun _ => 1⟩

/-- Kipf and Welling's normalized graph: `withSelfLoops g` with `gcnWeights g`. -/
def gcn (g : Graph n) : WeightedGraph n :=
  ⟨g.withSelfLoops, g.gcnWeights⟩

end Graph

namespace functional

open Ops

/-- Row `index[k]` of `x : [n, k]` at every position `k` of `index`, one `Op.embedding` (a row
gather on the device). PyTorch analogue: `x[index]` (`torch.index_select(x, 0, index)`). -/
def gatherRows {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {n width count : Nat}
    (x : Ref (m := m) (α := α) [n, width]) (index : Tensor (Fin n) [count]) :
    m (Ref (m := m) (α := α) [count, width]) :=
  embedding (m := m) (α := α) (Ops.dataConst (m := m) (α := α) index) x

/-- `base : [n, width]` with update row `k` folded into row `index[k]` by `reduce`, in update order
from the base row (`Op.scatter` along the node axis with the base included): added for
`.sum`, by `Context.maximum` for `.max`, by `Context.minimum` for `.min`. PyTorch analogue:
`base.index_add(0, index, updates)` for `.sum` and `base.scatter_reduce(0, index, updates,
"amax")` (index broadcast over the row) for `.max`. -/
def scatterRows {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {n width count : Nat}
    (reduce : ReduceOp)
    (base : Ref (m := m) (α := α) [n, width]) (index : Tensor (Fin n) [count])
    (updates : Ref (m := m) (α := α) [count, width]) :
    m (Ref (m := m) (α := α) [n, width]) :=
  Ops.apply (m := m) (α := α)
    (.scatter (s := [n, width]) (t := [count]) (.reduce reduce true) [⟨0, by simp⟩]
      (List.nodup_singleton _)) (base, Ops.dataConst (m := m) (α := α) index, updates, ())

/-- A vector along the edges broadcasts to the rows of the messages, at axis `0`. -/
theorem edgeAxis (count width : Nat) :
    Shape.BroadcastDims [count] [count, width] fun _ => ⟨0, by simp⟩ :=
  Shape.broadcastDims_axis [count, width] ⟨0, by simp⟩

/-- The messages of the edges, `w_k · x[source k]`, summed into their targets:
`Σ_{k : target k = i} w_k · x[source k]` at node `i`, each node's sum folded from `+0` in edge order
(`gatherRows`, `Op.mul` by the weights broadcast along the edge axis when `weight` is given,
`scatterRows .sum` into zeros). Over `ℝ` it is `Graph.adjacency g w · x` (`propagate_eq_matmul`).
PyTorch analogue:
`torch.zeros(n, width).index_add_(0, target, w[:, None] * x[source])`, PyTorch Geometric's
`propagate` with `aggr="add"`, JAX's `jax.ops.segment_sum(w[:, None] * x[source], target, n)`. -/
def propagate {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {n width : Nat} (g : Graph n)
    (x : Ref (m := m) (α := α) [n, width]) (weight : Option (Ref (m := m) (α := α) [g.count])) :
    m (Ref (m := m) (α := α) [n, width]) := do
  let gathered ← gatherRows (m := m) (α := α) x g.source
  let messages ← match weight with
    | none => pure gathered
    | some w => do
        -- The weights along the edge axis of the messages, the axis of `w` placed at axis `0`.
        let spread ← Ops.apply (m := m) (α := α)
          (.broadcast (s := [g.count]) (t := [g.count, width]) (fun _ => ⟨0, by simp⟩)
            (edgeAxis g.count width)) (w, ())
        Ops.apply (m := m) (α := α) (.mul (s := [g.count, width])) (spread, gathered, ())
  let zeros ← full (m := m) (α := α) [n, width] 0
  scatterRows (m := m) (α := α) .sum zeros g.target messages

/-- The softmax of the edge scores `[count, width]` over the incoming edges of each target, column
by column: `exp (s_k - m[target k]) / Σ_{l : target l = target k} exp (s_l - m[target k])`, `m` the
maximum over the incoming edges (`scatterRows .max` from `-∞`), detached (`Op.detach`, as PyTorch
Geometric's `softmax`), so every exponent is at most zero and the largest is zero. Over `ℝ` the
shift changes neither the value nor the gradient. PyTorch analogue:
`torch_geometric.utils.softmax(scores, target, num_nodes=n)`. -/
def segmentSoftmax {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {n width : Nat} (g : Graph n)
    (scores : Ref (m := m) (α := α) [g.count, width]) :
    m (Ref (m := m) (α := α) [g.count, width]) := do
  let held ← Ops.apply (m := m) (α := α) (.detach (s := [g.count, width])) (scores, ())
  let lowest ← full (m := m) (α := α) [n, width] (-(1 / 0))
  let maxima ← scatterRows (m := m) (α := α) .max lowest g.target held
  let shift ← gatherRows (m := m) (α := α) maxima g.target
  let shifted ← Ops.apply (m := m) (α := α) (.sub (s := [g.count, width])) (scores, shift, ())
  let weights ← Ops.apply (m := m) (α := α) (.exp (s := [g.count, width])) (shifted, ())
  let zeros ← full (m := m) (α := α) [n, width] 0
  let totals ← scatterRows (m := m) (α := α) .sum zeros g.target weights
  let denominators ← gatherRows (m := m) (α := α) totals g.target
  Ops.apply (m := m) (α := α) (.div (s := [g.count, width]) .none) (weights, denominators, ())

/-! ## The denotation over `ℝ` -/

/-- The pure run of `propagate` with weights: the sum scatter of the weighted source rows into the
broadcast zero. -/
theorem propagate_id {α : Type} [Storage α] [Context α] {n width : Nat} (g : Graph n)
    (x : Tensor α [n, width]) (w : Tensor α [g.count]) :
    propagate (m := Id) (α := α) g x (some w) =
      Op.scatterForward (.reduce .sum true) [⟨0, by simp⟩]
        (Tensor.broadcast (Tensor.full Shape.scalar (0 : α)) [n, width]
          (Shape.scalar_canBroadcastTo _).dims (Shape.scalar_canBroadcastTo _).broadcastDims)
        g.target
        (Tensor.broadcast w [g.count, width] (fun _ => ⟨0, by simp⟩)
            (edgeAxis g.count width) *
          (show Tensor α [g.count, width] from Tensor.embedding x g.source)) :=
  rfl

/-- Over `ℝ`, entry `(i, j)` of the pure sum scatter of `updates : [count, width]` into the
broadcast zero at `index` (the last step of `propagate`) is the sum of the update rows landing on
row `i`, at column `j`. -/
theorem scatterForward_zero_apply {n width count : Nat} (index : Tensor (Fin n) [count])
    (updates : Tensor ℝ [count, width]) (i : Fin n) (j : Fin width) :
    Op.scatterForward (.reduce .sum true) [⟨0, by simp⟩]
        (Tensor.broadcast (Tensor.full Shape.scalar (0 : ℝ)) [n, width]
          (Shape.scalar_canBroadcastTo _).dims (Shape.scalar_canBroadcastTo _).broadcastDims)
        index updates (i, j, ()) =
      ∑ k : Fin count, if index.getScalar k = i then updates (k, j, ()) else 0 := by
  have hzero : Tensor.broadcast (Tensor.full Shape.scalar (0 : ℝ)) [n, width]
      (Shape.scalar_canBroadcastTo _).dims (Shape.scalar_canBroadcastTo _).broadcastDims =
      Tensor.full [n, width] 0 :=
    Tensor.ext fun c => by rw [Tensor.broadcast_apply, Tensor.full_apply, Tensor.full_apply]
  have hscatter : Op.scatterForward (.reduce .sum true) [⟨0, by simp⟩]
      (Tensor.broadcast (Tensor.full Shape.scalar (0 : ℝ)) [n, width]
        (Shape.scalar_canBroadcastTo _).dims (Shape.scalar_canBroadcastTo _).broadcastDims)
      index updates = Tensor.embeddingBackward index updates := by
    rw [hzero]
    rfl
  rw [hscatter, embeddingBackward_eq_sumFibers]
  simp only [Tensor.sumFibers, Tensor.get_ofCoordFn]
  let e : Fin count × Fin width ≃ Shape.Coord ([count] ++ [width]) :=
    ⟨fun p => (p.1, p.2, ()), fun c => (c.1, c.2.1), fun _ => rfl, fun ⟨_, _, ⟨⟩⟩ => rfl⟩
  rw [← e.sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases hk : index.getScalar k = i
  · rw [ite_eq_left hk, Finset.sum_eq_single j]
    · refine ite_eq_left ?_
      show (index.getScalar k, j, ()) = (i, j, ())
      rw [hk]
    · intro b _ hb
      refine ite_eq_right fun h => hb ?_
      have h' : (index.getScalar k, b, ()) = (i, j, ()) := h
      exact congrArg (fun c : Fin n × Fin width × Unit => c.2.1) h'
    · intro h
      exact absurd (Finset.mem_univ j) h
  · rw [ite_eq_right hk]
    refine Finset.sum_eq_zero fun b _ => ite_eq_right fun h => hk ?_
    have h' : (index.getScalar k, b, ()) = (i, j, ()) := h
    exact congrArg (fun c : Fin n × Fin width × Unit => c.1) h'

/-- Over `ℝ`, entry `(i, j)` of the pure `propagate` is `Σ_{k : target k = i} w_k · x[source k, j]`,
for every graph, every row width and every weight vector, `w = 1` without weights. -/
theorem propagate_apply {n width : Nat} (g : Graph n) (x : Tensor ℝ [n, width])
    (weight : Option (Tensor ℝ [g.count])) (i : Fin n) (j : Fin width) :
    (show Tensor ℝ [n, width] from propagate (m := Id) (α := ℝ) g x weight) (i, j, ()) =
      ∑ k : Fin g.count, if g.target.getScalar k = i then
        (weight.getD (Tensor.full _ 1)).getScalar k * x (g.source.getScalar k, j, ()) else 0 := by
  cases weight with
  | none =>
      have hid : (show Tensor ℝ [n, width] from propagate (m := Id) (α := ℝ) g x none) =
          Op.scatterForward (.reduce .sum true) [⟨0, by simp⟩]
            (Tensor.broadcast (Tensor.full Shape.scalar (0 : ℝ)) [n, width]
              (Shape.scalar_canBroadcastTo _).dims (Shape.scalar_canBroadcastTo _).broadcastDims)
            g.target (show Tensor ℝ [g.count, width] from Tensor.embedding x g.source) :=
        rfl
      rw [hid, scatterForward_zero_apply]
      refine Finset.sum_congr rfl fun k _ => ?_
      split
      · rw [Option.getD_none, Tensor.getScalar_eq_apply, Tensor.full_apply, one_mul]
        exact embedding_apply x g.source (k, j, ())
      · rfl
  | some w =>
      rw [propagate_id, scatterForward_zero_apply]
      refine Finset.sum_congr rfl fun k _ => ?_
      split
      · rw [Option.getD_some, Tensor.mul_apply, Tensor.broadcast_apply]
        congr 1
        · rw [Tensor.getScalar_eq_apply]
          congr 1
          refine Shape.Coord.ext_val fun d => ?_
          have hd : d = ⟨0, by simp⟩ := Fin.ext (by have := d.isLt; simp at this; omega)
          subst hd
          rw [Shape.Coord.get_ofFun]
          split
          · rename_i h
            have hone : g.count = 1 := h
            have hk := k.isLt
            show 0 = k.val
            omega
          · rfl
        · exact embedding_apply x g.source (k, j, ())
      · rfl

/-- Over `ℝ`, the pure `propagate` along `g` with the weights `w` (unit weights without them) is the
product `Graph.adjacency g w · x` with the dense weighted adjacency, for every graph, every row
width and every weight vector: GCN's `Â · X` of Kipf and Welling with `Â` stored as an edge list. -/
theorem propagate_eq_matmul {n width : Nat} (g : Graph n) (x : Tensor ℝ [n, width])
    (weight : Option (Tensor ℝ [g.count])) :
    propagate (m := Id) (α := ℝ) g x weight =
      Tensor.matmul (g.adjacency (weight.getD (Tensor.full _ 1))) x := by
  refine Tensor.ext fun c => ?_
  obtain ⟨i, j, ⟨⟩⟩ := c
  rw [propagate_apply, Tensor.matmul_apply]
  have hfold : ∀ f : Fin n → ℝ, (List.finRange n).foldl (fun s k => s + f k) 0 = ∑ k, f k :=
    fun f => by rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map]
  refine Eq.trans ?_ (hfold _).symm
  simp only [Graph.adjacency, Tensor.get2, Tensor.get_ofCoordFn, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  by_cases he : g.target.getScalar e = i
  · rw [ite_eq_left he, Finset.sum_eq_single (g.source.getScalar e)]
    · rw [ite_eq_left ⟨he, rfl⟩]
    · intro b _ hb
      rw [ite_eq_right fun h => hb h.2.symm, zero_mul]
    · intro h
      exact absurd (Finset.mem_univ _) h
  · rw [ite_eq_right he]
    exact (Finset.sum_eq_zero fun b _ => by rw [ite_eq_right fun h => he h.1, zero_mul]).symm

end functional
end nn
end TorchLean
