/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.Exec
public import TorchLean.Verify.CROWN.FlatBox.Backward

/-!
# CROWN on operator graphs

Two affine bound passes on a graph of registered operators (`TorchLean.IR.Graph`), each reading an
interval table `ibp` (for instance `runIBP`'s) and a designated input node (`AffineContext`).

The backward pass bounds a linear objective of one node's value by affine forms in the input. A
reverse sweep (`sweep`) carries an interval coefficient per node and a two-sided constant, both
rounded outward through `BoundOps`, from the objective's node to the input. A lower sweep and an
upper sweep run separately (`backwardObjective?`), and the lower form comes from the first and the
upper from the second. A third sweep uses the shared rules alone, which discharge every product
and every ReLU against its box, and its form replaces either one when it is tighter on the input's
box or when that direction's sweep fails.

The rules shared by both directions are `affineRule`. Detach and reshape pass the coefficient
unchanged. Sums and differences, a concatenation and a permutation pass it to the references. A
left-fold sum over any axes, with or without keepdim, passes it broadcast back along the summed axes
(`sumBackward?`), so each input entry gets the coefficient of the output entry it is summed into. A
slice along any axes with any steps passes it written back to the entries it reads, with zero
elsewhere (`sliceBackward?`). A linear map with constant weight and bias passes the transposed
coefficient to its input. It needs the coefficient to have the width of one output row and the
transposed coefficient the input's width, and ends the sweep otherwise. A convolution with constant
kernel and bias passes the transposed convolution of the coefficient over the same configuration,
in PyTorch's layout with the coefficient, the input and the kernel permuted into the order of the
positions of its dimension numbers (`convBackward?`). Gather, scatter, pad, flip, contract,
log-softmax, cumulative and sorting operators and custom operators end the sweep, and constants
and every other operator discharge the coefficient against their box.

`backwardRule` adds the products (`mul`, `matmul`, `scaledMatmul`) and ReLU. A product term `x·y`
with a point operand passes the scaled coefficient to the other operand. Otherwise a term whose
coefficient interval has one sign is replaced by a McCormick plane of the operand boxes, the lower
plane `ly·x + lx·y - lx·ly` or the upper plane `uy·x + lx·y - lx·uy` by direction and sign. A term
whose coefficient interval contains both signs is discharged against the product of the operand
boxes. A ReLU term `relu(x)` with `x` in `[lx, ux]` passes its coefficient to `x` when `0 ≤ lx` and
nothing when `ux ≤ 0` (`reluTerm`). Otherwise a coefficient interval of one sign takes, by direction
and sign, the line below ReLU, `relu x ≥ x` when `-lx < ux` and `relu x ≥ 0` otherwise, or the
chord above it, of slope `ux / (ux - lx)` and with the bias that keeps it above ReLU at both ends
rounded up (`ReLU.chordUpper`). A coefficient interval with both signs is discharged against
`[0, ux]`. A ReLU whose input has no box of its width discharges the coefficient against its own
box, and the other activations (sigmoid, tanh and the rest) always do.

`affineBounds?` is the backward pass's one query: a matrix objective at a node gives lower and upper
affine forms in the input, one pair per row, and the identity objective gives the node's own bounds
(`nodeBounds?`). `crownBoxes` uses it at every node. Node by node, the interval rule on the boxes
before the node is met with a supplied enclosing table and with the node's affine bounds evaluated
on the input box. `runCROWN` reads every node's affine bounds over those boxes, taking per row the
tighter on the input box of the query's forms and the constant forms of the node's box. Every meet
is the intersection `FlatBox.combine .meet`: within a pass a missing or disjoint box leaves the box
as it was (`meetOption`). Every box a wrapper returns is met with the interval box of its node
(`meetWith`), or for an objective with the objective on that box, so no rule gives a wider one.
Without that interval box, or when the two are disjoint, the wrapper is an error.

There is no whole-graph validity check: the importers reject ill-formed graphs, and on an imported
graph each node's rule fails on inputs it cannot handle. A node whose operator has no interval rule
has no box, nor has any node that reads it, and a box wrapper at such a node is an error. A sweep
fails when it reaches an operator that ends it, a missing box or a missing constant. When both
sweeps of a direction fail at a row, `affineBounds?` reports none and the box wrappers keep the
interval box of the queried node.

The forward pass (`alphaStep?`, `runAlphaCROWN`) gives a node affine lower and upper forms from
those of its references. It has rules for the input (the identity), constants, detach, a linear map
with constant weight and bias, a left-fold sum over any axes with or without keepdim (the linear map
of its fiber matrix `sumMatrix`), reshape and ReLU. ReLU uses α slopes and phases, with the α-CROWN
lower relaxation and the triangle upper relaxation or the relaxations the phases fix. Another input,
a matrix product and a custom operator have no forms, and every other operator gets the constant
forms of its box.

We wrote both passes by hand from Xu et al. (2020), Sec. 3.1. The backward pass is their backward
mode. A sweep starts with one objective row at its node, nothing elsewhere and the constant zero,
which is their Eq. (4) for one row, and each rule is an oracle `F_i` of their Eq. (5): it trades a
node's coefficient for coefficients of its references and a constant. Their Algorithm 2 orders the
nodes by a BFS that counts out-degrees. We sweep in decreasing index order. When references name
earlier nodes, every reader of a node has a larger index and is swept first, so the node's
coefficient is complete when the sweep reaches it.

The backward rules relax ReLU with the lines of CROWN (Zhang et al. 2018, Sec. 3.2): the chord
above and, below, the line of CROWN's adaptive slope, `1` when `u > -l` and `0` otherwise. Only the
direction rules have them, and the shared rules discharge a ReLU's coefficient against its box.

`outputBoxCROWN?` is the IBP+Backward hybrid of Xu et al.: `runIBP` gives every intermediate box
and one query runs at the output. `crownBoxes` runs a query at every operator node, the variant
they call very expensive, and each box it finds feeds the queries after it. A query costs three
sweeps per objective row (the shared rules, then the product and ReLU rules in each direction), so
the identity objective at a node of width 10 takes 30.

The output queries (`outputBox`, `outputBoxCROWN?`, `backwardObjectiveBox?`) take a graph output
`i`, by default `0`. A lowered graph (`IR.LoweredGraph`, `TorchLean.NN.IR.Lowering`) is queried at
its `graph` and `payload`. Its graph returns the value of the typed graph that `IR.recordForward`
records (`IR.lowerForward_eq_ok`), and no theorem relates that graph to the model's meaning under
the pure interpreter (`nn.Sequential.forwardState` at `Id`), where the model-level certificates are
stated, so a box from these queries certifies the recorded graph and not the source model.

The query on a supplied table reads only a table built from its input box: `backwardObjectiveBox?`
takes an `IntervalTable`, the boxes of `runIBP` or of `crownBoxes` over such a table, so a table
from another box, graph or payload cannot narrow its bound. The parts it is made of
(`objectiveBox?`, `objectiveForms`, `backwardObjective?`, `affineBounds?`, `nodeBounds?`) take any
table, and their boxes and forms bound the values only over a table whose boxes enclose them, which
their theorems assume.

The product planes are the bounds Shi et al. (2020, Sec. 3.3) give for `z = x·y`, two of the four
planes of the McCormick (1976) envelope. On each side the two McCormick planes leave the same
integral of the gap over the box (Shi et al., App. C), and like Shi et al. we take the one that
meets `x·y` along the edge `x = lx`.

The forward pass is the forward mode of Xu et al. (Algorithm 1, Eq. (2)) over the nodes in index
order, with the ReLU lines of α-CROWN (Xu et al. 2021, Eq. (5)). A ReLU reads `l` and `u` from
`ibp` and never evaluates the forms of its input to get them. α-CROWN optimizes the slopes in
`[0, 1]` by projected gradient descent (Eq. (9)), and we don't. A certificate supplies them
(`TorchLean.Verify.Certificate.CROWNNode` replays `alphaStep?` with its slopes), and a ReLU whose
slopes are not a vector of its width in `[0, 1]` has no forms (`ReLU.slopes?`). `runAlphaCROWN`
supplies none, so every ReLU there gets `ReLU.defaultAlphaVector`: CROWN's adaptive
slope (Sec. 3.2), 1 when `u > -l` and 0 otherwise. At the tie `u = -l` CROWN takes 1 and we take 0,
and either line leaves the area `u ^ 2 / 2` between itself and the ReLU. The rules reassociate the
scalar's own arithmetic, so `runAlphaCROWN` asks for the evidence `LawfulContext α`.

No theorem here relates these forms to a graph's values. At a lawful scalar the boxes and forms of
the backward queries enclose the values of a successful real run (`outputBox_encloses_of_run`,
`objectiveBox?_of_run` over a table whose boxes enclose the run, `backwardObjectiveBox?_of_run`,
`crownBoxes_encloses` and `runCROWN_encloses` in `Op.BackwardRun`), and at `ℝ` the forward forms
do (`runAlphaCROWN_encloses` in `Op.Alpha`).

References:
- Xu et al., "Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond",
  NeurIPS 2020, arXiv:2002.12920: Sec. 3.1, Eq. (2) to (5), Algorithms 1 and 2.
- Zhang et al., "Efficient Neural Network Robustness Certification with General Activation
  Functions", NeurIPS 2018, arXiv:1811.00866: Sec. 3.2.
- Xu et al., "Fast and Complete: Enabling Complete Neural Network Verification with Rapid and
  Massively Parallel Incomplete Verifiers", ICLR 2021, arXiv:2011.13824: Eq. (5) and (9).
- Shi et al., "Robustness Verification for Transformers", ICLR 2020, arXiv:2002.06622: Sec. 3.3
  and App. C.
- McCormick, "Computability of global solutions to factorable nonconvex programs: Part I. Convex
  underestimating problems", Mathematical Programming 10(1), 147-175, 1976, doi:10.1007/BF01580665.
-/

@[expose] public section

namespace TorchLean.IR.MatmulDims
open TorchLean.Tensor
open TorchLean.Shape (Coord)

/-- Over a batch shape `S` that broadcasts to `T`, `batchIndex` sends each index of `T` to an index
of `S`. -/
theorem batchIndex_lt {S T : Shape}
    (h : Shape.CanBroadcastTo S T) {idx : Nat}
    (hidx : idx < T.size) : IR.MatmulDims.batchIndex S T idx < S.size := by
  obtain ⟨c, hc⟩ := Coord.linearize_surjective (s := T) ⟨idx, hidx⟩
  have hval : idx = (Coord.linearize c).val := by rw [hc]
  rw [hval, IR.MatmulDims.batchIndex_linearize S h c _
    (IR.MatmulDims.index_broadcastSource_rightAligned h c)]
  exact (Coord.linearize _).isLt

end TorchLean.IR.MatmulDims

namespace TorchLean.CROWN.Op
section MatmulLayoutBounds

/-- The result of a matrix product layout has width `b.size * (m * p)`. -/
theorem matmulLayout_outShape_size {lv rv : Bool} {bA bB b : Shape} {m n p : Nat}
    (hl : lv = true → m = 1) (hr : rv = true → p = 1) :
    (matmulLayout lv rv bA bB b m n p).outShape.size = b.size * (m * p) := by
  cases lv <;> cases rv <;>
    simp_all [matmulLayout, Shape.size_append]

/-- The left operand of a matrix product layout has width `bA.size * (m * n)`. -/
theorem matmulLayout_leftShape_size {lv rv : Bool} {bA bB b : Shape} {m n p : Nat}
    (hl : lv = true → m = 1) :
    (matmulLayout lv rv bA bB b m n p).leftShape.size = bA.size * (m * n) := by
  simp only [matmulLayout]
  rw [Shape.size_matmulLeft hl, Shape.size_append]
  simp

/-- The right operand of a matrix product layout has width `bB.size * (n * p)`. -/
theorem matmulLayout_rightShape_size {lv rv : Bool} {bA bB b : Shape} {m n p : Nat}
    (hr : rv = true → p = 1) :
    (matmulLayout lv rv bA bB b m n p).rightShape.size = bB.size * (n * p) := by
  simp only [matmulLayout]
  rw [Shape.size_matmulRight hr, Shape.size_append]
  simp

/-- When `bA` broadcasts to `b`, a matrix product layout reads a left operand coordinate in range
at every result coordinate `o` and contraction index `t < n`. -/
theorem matmulLayout_leftIndex_lt {lv rv : Bool} {bA bB b : Shape} {m n p : Nat}
    (hl : lv = true → m = 1) (hr : rv = true → p = 1) (hA : Shape.CanBroadcastTo bA b)
    {o t : Nat} (ho : o < (matmulLayout lv rv bA bB b m n p).outShape.size) (ht : t < n) :
    (matmulLayout lv rv bA bB b m n p).leftIndex o t <
      (matmulLayout lv rv bA bB b m n p).leftShape.size := by
  rw [matmulLayout_outShape_size hl hr] at ho
  rw [matmulLayout_leftShape_size hl]
  simp only [IR.MatmulDims.leftIndex, matmulLayout]
  have hmp : 0 < m * p := by
    rcases Nat.eq_zero_or_pos (m * p) with h0 | h0
    · rw [h0, Nat.mul_zero] at ho; omega
    · exact h0
  have hp0 : 0 < p := Nat.pos_of_mul_pos_left hmp
  have hB : o / (m * p) < b.size := (Nat.div_lt_iff_lt_mul hmp).2 ho
  have hbi := IR.MatmulDims.batchIndex_lt hA hB
  have hrow : o % (m * p) / p < m :=
    (Nat.div_lt_iff_lt_mul hp0).2 (Nat.mod_lt _ hmp)
  generalize IR.MatmulDims.batchIndex bA b (o / (m * p)) = bi at hbi ⊢
  generalize o % (m * p) / p = row at hrow ⊢
  have h1 : row * n + t < m * n := by
    have : (row + 1) * n ≤ m * n := Nat.mul_le_mul_right n hrow
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have h2 : (bi + 1) * (m * n) ≤ bA.size * (m * n) := Nat.mul_le_mul_right _ hbi
  rw [Nat.add_mul, Nat.one_mul] at h2
  omega

/-- When `bB` broadcasts to `b`, a matrix product layout reads a right operand coordinate in range
at every result coordinate `o` and contraction index `t < n`. -/
theorem matmulLayout_rightIndex_lt {lv rv : Bool} {bA bB b : Shape} {m n p : Nat}
    (hl : lv = true → m = 1) (hr : rv = true → p = 1) (hB : Shape.CanBroadcastTo bB b)
    {o t : Nat} (ho : o < (matmulLayout lv rv bA bB b m n p).outShape.size) (ht : t < n) :
    (matmulLayout lv rv bA bB b m n p).rightIndex o t <
      (matmulLayout lv rv bA bB b m n p).rightShape.size := by
  rw [matmulLayout_outShape_size hl hr] at ho
  rw [matmulLayout_rightShape_size hr]
  simp only [IR.MatmulDims.rightIndex, matmulLayout]
  have hmp : 0 < m * p := by
    rcases Nat.eq_zero_or_pos (m * p) with h0 | h0
    · rw [h0, Nat.mul_zero] at ho; omega
    · exact h0
  have hp0 : 0 < p := Nat.pos_of_mul_pos_left hmp
  have hb : o / (m * p) < b.size := (Nat.div_lt_iff_lt_mul hmp).2 ho
  have hbi := IR.MatmulDims.batchIndex_lt hB hb
  have hcol : o % p < p := Nat.mod_lt _ hp0
  generalize IR.MatmulDims.batchIndex bB b (o / (m * p)) = bi at hbi ⊢
  generalize o % p = col at hcol ⊢
  have h1 : t * p + col < n * p := by
    have : (t + 1) * p ≤ n * p := Nat.mul_le_mul_right p ht
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have h2 : (bi + 1) * (n * p) ≤ bB.size * (n * p) := Nat.mul_le_mul_right _ hbi
  rw [Nat.add_mul, Nat.one_mul] at h2
  omega

/-- With `bA` and `bB` broadcasting to `b`, a matrix product layout reads operand coordinates in
range of operand boxes of the layout's widths at every result coordinate and contraction index. -/
theorem matmulLayout_index_lt {lv rv : Bool} {bA bB b : Shape} {m n p : Nat}
    (hl : lv = true → m = 1) (hr : rv = true → p = 1) (hA : Shape.CanBroadcastTo bA b)
    (hB : Shape.CanBroadcastTo bB b) {nx ny : Nat}
    (hnx : nx = (matmulLayout lv rv bA bB b m n p).leftShape.size)
    (hny : ny = (matmulLayout lv rv bA bB b m n p).rightShape.size)
    (o : Fin (matmulLayout lv rv bA bB b m n p).outShape.size)
    (t : Fin (matmulLayout lv rv bA bB b m n p).inner) :
    (matmulLayout lv rv bA bB b m n p).leftIndex o t < nx ∧
      (matmulLayout lv rv bA bB b m n p).rightIndex o t < ny :=
  ⟨hnx ▸ matmulLayout_leftIndex_lt hl hr hA o.isLt t.isLt,
    hny ▸ matmulLayout_rightIndex_lt hl hr hB o.isLt t.isLt⟩

end MatmulLayoutBounds
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.Op

open Tensor
open Graph CROWN.Directed
open FloatLib.Numerics (Interval)

variable {α : Type} [Storage α] [Context α] [BoundOps α]

/-- The id of the node of graph input `k`. -/
def inputId? (G : IR.Graph) (k : Nat) : Option Nat :=
  (List.range G.nodes.size).find? fun id =>
    match G.nodes[id]? with
    | some (.input j _) => j == k
    | _ => false

end TorchLean.CROWN.Op

namespace TorchLean.IR.Graph
open TorchLean.CROWN
open FloatLib.Numerics (Interval)
variable {α : Type} [Storage α] [Context α] [BoundOps α]

/-- The number of entries of output `0` of node `id`. -/
def outputSize? (G : IR.Graph) (id : Nat) : Option Nat :=
  match G.nodes[id]? with
  | some (.input _ p) => some p.shape.size
  | some (.const p) => some p.shape.size
  | some (.op ⟨_, outs, _⟩ _) => outs.head?.map (·.shape.size)
  | none => none

end TorchLean.IR.Graph

namespace TorchLean.CROWN.Op
open Tensor
open Graph CROWN.Directed
open FloatLib.Numerics (Interval)
variable {α : Type} [Storage α] [Context α] [BoundOps α]

/-- `B` met with the box `I` when there is one (`FlatBox.combine .meet`), and `B` itself when there
is none or the meet gives none: a box that may tighten `B`. -/
def meetOption (I : Option (FlatBox α)) (B : FlatBox α) : FlatBox α :=
  match I with
  | some J =>
      match J.combine .meet B with
      | .ok C => C
      | .error _ => B
  | none => B

/-- `B` met with the box of node `id` in `ibp` (`FlatBox.combine .meet`), a box that must bound the
node. It is an error when there is no box there, that box has another size, or the meet gives none.
-/
def meetWith (ibp : Array (Option (FlatBox α))) (id : Nat) (B : FlatBox α) :
    Except String (FlatBox α) :=
  match (ibp[id]?).join with
  | some I =>
      match B.combine .meet I with
      | .ok C => pure C
      | .error (.mismatch _ n) =>
          throw s!"interval box of node {id} has {n} entries, the CROWN box {B.dim}"
      | .error .unordered =>
          throw s!"the CROWN and interval boxes of node {id} are disjoint or NaN at an entry"
  | none => throw s!"no interval box at node {id}"

/-! ## Backward pass -/

/-- Discharge the coefficient `aY` of node `id` against its box in `ibp`, failing when the node has
no box. -/
def consumeAt (ibp : Array (Option (FlatBox α))) (st : State α) (id : Nat)
    (aY : FlatBox α) : State α :=
  match (ibp[id]?).join with
  | some B => consume st aY B
  | none => st.fail

/-- The coefficient pulled back through a sum over `dims` of `s`: the broadcast back along
`Shape.reduceAxes`, the sum's adjoint (`Tensor.dot_reduce_sum`), applied to both endpoints, so each
input entry gets the coefficient of the output entry it is summed into. -/
def sumBackward? [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
    (aY : FlatBox α) : Option (FlatBox α) :=
  Op.endpointsBox? (.broadcast (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim))
    aY

omit [BoundOps α] in
/-- The matrix of a sum over `dims` of `s` on flat entries: one at row `o` and column `j` when input
entry `j` broadcasts from output entry `o` along `Shape.reduceAxes`, so lies in its fiber, and zero
elsewhere. -/
def sumMatrix {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool) :
    Tensor α [(s.reduce dims keepdim).size, s.size] :=
  Tensor.stackLeading fun o => Tensor.stackLeading fun j => Tensor.scalar
    (if Shape.Coord.linearize (broadcastSource (s.reduceAxes dims keepdim)
        (s.reduce_broadcastDims dims keepdim) (Shape.Coord.unlinearize j)) = o then 1 else 0)

omit [BoundOps α] in
/-- The coefficient pulled back through a slice of `s` along `dims`: `Tensor.sliceBackward`, the
slice's adjoint (`Tensor.inner_slice`), applied to both endpoints, so each entry the slice reads
gets the coefficient of the output entry that reads it and every other entry zero. -/
def sliceBackward? {s : Shape} (dims : List (Fin s.rank)) (starts stops steps : List Nat)
    (aY : FlatBox α) : Option (FlatBox α) :=
  if h : aY.dim = (s.slice dims starts stops steps).size then
    let back (y : Tensor α [aY.dim]) : Tensor α [s.size] :=
      Tensor.reshape (Tensor.sliceBackward dims starts stops steps
        (Tensor.reshape y _ ((Shape.size_vector _).trans h))) [_] (Shape.size_vector _).symm
    some ⟨s.size, back aY.box.lo, back aY.box.hi⟩
  else none

end TorchLean.CROWN.Op

namespace TorchLean.CROWN
open FloatLib.Numerics (Interval)
variable {α : Type} [Storage α] [Context α] [BoundOps α]

/-- Coefficients collected per entry of an operand of `n` entries, `none` where no term reached
it. -/
abbrev PartialCoefficients (α : Type) (n : Nat) := Tensor (Option (Interval α)) [n]

end TorchLean.CROWN

namespace TorchLean.CROWN.PartialCoefficients
open FloatLib.Numerics (Interval)
variable {α : Type} [Storage α] [Context α] [BoundOps α]

/-- Add the interval `v` to entry `i`, rounding outward. -/
def add {n : Nat} (a : CROWN.PartialCoefficients α n) (i : Fin n) (v : Interval α) :
    CROWN.PartialCoefficients α n :=
  a.modify (i, ()) fun
    | some w => some ⟨BoundOps.addDown w.lo v.lo, BoundOps.addUp w.hi v.hi⟩
    | none => some v

end TorchLean.CROWN.PartialCoefficients

namespace TorchLean.CROWN.Op
open Tensor
open Graph CROWN.Directed
open FloatLib.Numerics (Interval)
variable {α : Type} [Storage α] [Context α] [BoundOps α]

/-- The negation of the product `e·f`, as an outward interval. -/
def negProduct (e f : α) : Interval α :=
  ⟨BoundOps.subDown 0 (BoundOps.mulUp e f), BoundOps.subUp 0 (BoundOps.mulDown e f)⟩

end TorchLean.CROWN.Op

namespace TorchLean.CROWN.PartialCoefficients
open FloatLib.Numerics (Interval)
variable {α : Type} [Storage α] [Context α] [BoundOps α]

/-- An operand's collected coefficients as a box of its `n` entries (zero where no term reached
it), or none when no term reached it. -/
def toBox? {n : Nat} (a : CROWN.PartialCoefficients α n) : Option (FlatBox α) :=
  if (List.finRange n).any fun i => (a.getScalar i).isSome then
    some ⟨n, Tensor.ofFn fun i => ((a.getScalar i).map (·.lo)).getD 0,
           Tensor.ofFn fun i => ((a.getScalar i).map (·.hi)).getD 0⟩
  else none

end TorchLean.CROWN.PartialCoefficients

namespace TorchLean.CROWN.Op
open Tensor
open Graph CROWN.Directed
open FloatLib.Numerics (Interval)
variable {α : Type} [Storage α] [Context α] [BoundOps α]

/-- The coefficients of a convolution's input and its constant from the coefficient `aY` of its
output, in the layout `channelsFirstConvBox?` reads (kernel `(outC, inC / groups, kernel...)`, input
`(n, inC, spatial...)`): the transposed convolution of `aY` with the kernel `K` over the same
stride, padding and dilation, and the bias term `Σ aY · b` in output order, each product and sum
rounded outward (no input coefficient when no term reaches the input). None for another layout or
when the input box `X` or `aY` has another size. A tap inside the input adds to the input's table at
its flat index, which the layout checks keep below `X.dim` (`channelsFirstConvBackward?_sound`). -/
def channelsFirstConvBackward? {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat) (K : Tensor α k)
    (b : Tensor α [k.extent (dims.kernel ⟨0, by omega⟩)]) (X aY : FlatBox α) :
    Option (Option (FlatBox α) × Interval α) :=
  match s, k, dims, K, b with
  | N :: C :: sp, O :: I :: ks, dims, K, b =>
      let outSp := (List.finRange r).map fun j =>
        Shape.windowCount (sp.getD j.val 0) (ks.getD j.val 0) (stride j)
          (dilation j) (padLow j) (padHigh j)
      let size (l : List Nat) : Nat := l.foldl (· * ·) 1
      if ChannelsFirst dims ∧ I = C / groups ∧ ks.length = r ∧ sp.length = r ∧ groups ∣ O ∧
          X.dim = N * (C * size sp) ∧ aY.dim = N * (O * size outSp) then
        let flat (extents idx : List Nat) : Nat :=
          (extents.zip idx).foldl (fun acc (e, i) => acc * e + i) 0
        let strides := (List.finRange r).map stride
        let dilations := (List.finRange r).map dilation
        let pads := (List.finRange r).map padLow
        let init : CROWN.PartialCoefficients α X.dim × Interval α := (Tensor.full _ none, ⟨0, 0⟩)
        let (cx, c) := (List.range N).foldl (fun acc n =>
          (List.range O).foldl (fun acc oc =>
            Conv.foldlIndices outSp acc fun (cx, c) outIdx =>
              let o := (n * O + oc) * size outSp + flat outSp outIdx
              let a : Interval α := ⟨getAtOrZero aY.box.lo [o], getAtOrZero aY.box.hi [o]⟩
              let bias := getAtOrZero b [oc]
              let t := Interval.mul a (.point bias)
              let cx := (List.range I).foldl (fun cx lc =>
                let ic := oc / (O / groups) * I + lc
                Conv.foldlIndices ks cx fun cx kIdx =>
                  match Conv.dilatedInputIndex? outIdx kIdx strides dilations
                      pads with
                  | some inIdx =>
                      let j := (n * C + ic) * size sp + flat sp inIdx
                      if (inIdx.zip sp).all (fun (i, e) => decide (i < e)) then
                        if hj : j < X.dim then
                          let w := getAtOrZero K (oc :: lc :: kIdx)
                          PartialCoefficients.add cx ⟨j, hj⟩ (Interval.mul a (.point w))
                        else cx
                      else cx
                  | none => cx) cx
              (cx, ⟨BoundOps.addDown c.lo t.lo, BoundOps.addUp c.hi t.hi⟩)) acc) init
        some (PartialCoefficients.toBox? cx, c)
      else none
  | _, _, _, _, _ => none

/-- The coefficients of a convolution's input in any layout and its constant from the coefficient
`aY` of its output: `aY` permuted into the order of the positions of `dims`,
`channelsFirstConvBackward?` in PyTorch's layout `dims.atPositions`, and the input's coefficients
permuted back into the layout of the input (`convBackward?_sound`). Only the size of the input box
`X` is read, which the permutation keeps. -/
def convBackward? {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat) (K : Tensor α k)
    (b : Tensor α [k.extent (dims.kernel ⟨0, by omega⟩)]) (X aY : FlatBox α) :
    Option (Option (FlatBox α) × Interval α) := do
  let aY ← Op.permuteBox?
    (Shape.positionPerm (dims.output stride padLow padHigh (fun _ => 1) dilation 1)) _
    (Shape.conv_atPositions dims stride padLow padHigh (fun _ => 1) dilation 1) aY
  let (aX, c) ← channelsFirstConvBackward? dims.atPositions stride padLow padHigh dilation groups
    (Tensor.permute K (Shape.positionPerm dims.kernel) _ (k.atPositions_eq_permute _)) b X aY
  match aX with
  | none => pure (none, c)
  | some aX =>
      let hin := s.atPositions_eq_permute dims.input
      let aX ← Op.permuteBox? (Shape.unpermute _ _ hin) _ (Shape.permute_unpermute _ _ hin).symm aX
      pure (some aX, c)

/-- The backward rules both directions share, at the coefficient `aY` of node `id`. -/
def affineRule [Op.Capabilities α] (G : IR.Graph) (P : IR.Payload α)
    (ibp : Array (Option (FlatBox α))) (st : State α) (id : Nat) (aY : FlatBox α) :
    IR.Operator → List IR.Ref → State α
  | ⟨_, _, .detach⟩, [r] => State.addCoefficient st r.node aY
  | ⟨_, _, .reshape _⟩, [r] => State.addCoefficient st r.node aY
  | ⟨_, _, .add⟩, [r₁, r₂] => State.addCoefficient (State.addCoefficient st r₁.node aY) r₂.node aY
  | ⟨_, _, .sub⟩, [r₁, r₂] =>
      State.addCoefficient (State.addCoefficient st r₁.node aY) r₂.node (FlatBox.neg aY)
  | ⟨_, _, .linear (lead := L) (inDim := n) (outDim := m)⟩, [rW, rb, rx] =>
      match constAt? G P rW (.value [m, n]), constAt? G P rb (.value [m]) with
      | some W, some b =>
          match Directed.linearBackward? L.size aY W b with
          | some (aX, c) => addConstant (State.addCoefficient st rx.node aX) c.lo c.hi
          | none => st.fail
      | _, _ => st.fail
  | ⟨_, _, .reduce .sum dims keepdim _⟩, [r] =>
      match sumBackward? dims keepdim aY with
      | some aX => State.addCoefficient st r.node aX
      | none => st.fail
  | ⟨_, _, .cat (s := s) dim sizes⟩, refs =>
      let layout := catLayout s dim.val sizes
      let contributions : Option (List (Nat × FlatBox α)) := do
        unless refs.length == layout.lengths.length do failure
        let boxes ← refs.mapM (box? ibp)
        unless (boxes.zip (List.finRange layout.lengths.length)).all
            (fun (B, i) => B.dim == (layout.parentShape i).size) do failure
        let coefficients ← catBackward? layout aY
        pure ((refs.map (·.node)).zip coefficients.toList)
      match contributions with
      | some parts => parts.foldl (fun state (p, c) => State.addCoefficient state p c) st
      | none => st.fail
  | ⟨_, _, .slice dims starts stops steps _⟩, [r] =>
      match sliceBackward? dims starts stops steps aY with
      | some aX => State.addCoefficient st r.node aX
      | none => st.fail
  | ⟨_, _, .permute σ _ hout⟩, [r] =>
      match Op.permuteBox? (Shape.unpermute _ σ hout) _ (Shape.permute_unpermute _ σ hout).symm aY
          with
      | some aX => State.addCoefficient st r.node aX
      | none => st.fail
  | ⟨_, _, .conv (k := k) dims stride padLow padHigh dilation groups _ _ _ _⟩,
      [rK, rb, rx] =>
      let back : Option (Option (FlatBox α) × Interval α) := do
        let K ← constAt? G P rK (.value k)
        let b ← constAt? G P rb (.value [k.extent (dims.kernel ⟨0, by omega⟩)])
        let X ← box? ibp rx
        convBackward? dims stride padLow padHigh dilation groups K b X aY
      match back with
      | some (aX, c) =>
          let st := match aX with
            | some B => State.addCoefficient st rx.node B
            | none => st
          addConstant st c.lo c.hi
      | none => st.fail
  | ⟨_, _, .gather ..⟩, _ | ⟨_, _, .scatter ..⟩, _ | ⟨_, _, .pad ..⟩, _ | ⟨_, _, .flip ..⟩, _
  | ⟨_, _, .contract ..⟩, _ | ⟨_, _, .logSoftmax ..⟩, _ | ⟨_, _, .cumsum ..⟩, _
  | ⟨_, _, .cumprod ..⟩, _ | ⟨_, _, .cummax ..⟩, _ | ⟨_, _, .cummin ..⟩, _ | ⟨_, _, .sort ..⟩, _
  | ⟨_, _, .topk ..⟩, _ | ⟨_, _, .custom ..⟩, _ => st.fail
  | _, _ => consumeAt ibp st id aY

/-- The contribution of the product term `x[i]·y[j]` with coefficient `a`, operands in the
intervals `x` and `y`, to the coefficients of `x` and `y` and to the constant. -/
def productTerm {nx ny : Nat} (dir : BoundDirection)
    (acc : CROWN.PartialCoefficients α nx × CROWN.PartialCoefficients α ny × Interval α)
    (a : Interval α) (i : Fin nx) (j : Fin ny) (x y : Interval α) :
    CROWN.PartialCoefficients α nx × CROWN.PartialCoefficients α ny × Interval α :=
  let (cx, cy, c) := acc
  let addC (v : Interval α) : Interval α := ⟨BoundOps.addDown c.lo v.lo, BoundOps.addUp c.hi v.hi⟩
  if !(decide (y.lo < y.hi)) then
      (PartialCoefficients.add cx i (Interval.mul a (.point y.lo)), cy, c)
  else if !(decide (x.lo < x.hi)) then
      (cx, PartialCoefficients.add cy j (Interval.mul a (.point x.lo)), c)
  else
    let nonneg := !(decide (a.lo < 0))
    let nonpos := !(decide (0 < a.hi))
    if nonneg || nonpos then
      -- Lower plane `x·y ≥ ly·x + lx·y - lx·ly` and upper plane `x·y ≤ uy·x + lx·y - lx·uy`.
      let useLower := match dir with
        | .lower => nonneg
        | .upper => !nonneg
      let (p, r) :=
        if useLower then (y.lo, Op.negProduct x.lo y.lo) else (y.hi, Op.negProduct x.lo y.hi)
      (PartialCoefficients.add cx i (Interval.mul a (.point p)),
        PartialCoefficients.add cy j (Interval.mul a (.point x.lo)),
        addC (Interval.mul a r))
    else
      (cx, cy, addC (Interval.mul a (Interval.mul x y)))

/-- The contribution of the term `relu(x[i])` with coefficient `a`, its argument in the interval
`x`, to the coefficients of `x` and to the constant, in the accumulator of the product terms (the
second table is left as it is). When `0 ≤ lx` ReLU is the identity on the interval and the term
passes `a` to `x[i]`, and when `ux ≤ 0` it is zero and the term adds nothing. Otherwise a
coefficient interval of one sign takes a line below ReLU or above it, by direction and sign. The
line below is `relu z ≥ z` when `-lx < ux` and `relu z ≥ 0` otherwise, CROWN's adaptive slope. The
line above is `ReLU.chordUpper` at the slope `ux / (ux - lx)` of `ReLU.relaxUpperScalar`, with its
bias rounded up. A coefficient interval with both signs is discharged against `[0, ux]`, which
holds `relu(x[i])`. -/
def reluTerm {nx ny : Nat} (dir : BoundDirection)
    (acc : CROWN.PartialCoefficients α nx × CROWN.PartialCoefficients α ny × Interval α)
    (a : Interval α) (i : Fin nx) (x : Interval α) :
    CROWN.PartialCoefficients α nx × CROWN.PartialCoefficients α ny × Interval α :=
  let (cx, cy, c) := acc
  let addC (v : Interval α) : Interval α := ⟨BoundOps.addDown c.lo v.lo, BoundOps.addUp c.hi v.hi⟩
  if !(decide (x.lo < 0)) then
    (PartialCoefficients.add cx i a, cy, c)
  else if !(decide (0 < x.hi)) then
    (cx, cy, c)
  else
    let nonneg := !(decide (a.lo < 0))
    let nonpos := !(decide (0 < a.hi))
    if nonneg || nonpos then
      let useLower := match dir with
        | .lower => nonneg
        | .upper => !nonneg
      if useLower then
        if decide (-x.lo < x.hi) then (PartialCoefficients.add cx i a, cy, c) else (cx, cy, c)
      else
        let r := ReLU.chordUpper x.lo x.hi (ReLU.relaxUpperScalar x.lo x.hi).slope
        (PartialCoefficients.add cx i (Interval.mul a (.point r.slope)), cy,
          addC (Interval.mul a (.point r.bias)))
    else
      (cx, cy, addC (Interval.mul a ⟨0, x.hi⟩))

/-- Apply collected coefficients and constant: add the operand coefficients to `rx` and `ry` and
the constant to the state. -/
def applyProduct {nx ny : Nat} (st : State α) (rx ry : Nat)
    (acc : CROWN.PartialCoefficients α nx × CROWN.PartialCoefficients α ny × Interval α) :
    State α :=
  let (cx, cy, c) := acc
  let st := match PartialCoefficients.toBox? cx with
    | some B => State.addCoefficient st rx B
    | none => st
  let st := match PartialCoefficients.toBox? cy with
    | some B => State.addCoefficient st ry B
    | none => st
  addConstant st c.lo c.hi

/-- The product terms of a matrix product at layout `dims` with output coefficients `a`
(`none`: the output entry has no coefficient), for operand boxes `L` and `R` with every
coordinate the layout reads in range (`matmulLayout_index_lt`). -/
def matmulTerms (dir : BoundDirection) (dims : IR.MatmulDims)
    (a : Fin dims.outShape.size → Option (Interval α)) (L R : FlatBox α)
    (hidx : ∀ o : Fin dims.outShape.size, ∀ t : Fin dims.inner,
      dims.leftIndex o t < L.dim ∧ dims.rightIndex o t < R.dim)
    (acc : CROWN.PartialCoefficients α L.dim × CROWN.PartialCoefficients α R.dim × Interval α) :
    CROWN.PartialCoefficients α L.dim × CROWN.PartialCoefficients α R.dim × Interval α :=
  (List.finRange dims.outShape.size).foldl (fun acc (o : Fin dims.outShape.size) =>
    match a o with
    | some ao =>
        (List.finRange dims.inner).foldl (fun acc (t : Fin dims.inner) =>
          let i : Fin L.dim := ⟨dims.leftIndex o t, (hidx o t).1⟩
          let j : Fin R.dim := ⟨dims.rightIndex o t, (hidx o t).2⟩
          Op.productTerm dir acc ao i j ⟨getAtOrZero L.box.lo [i.val], getAtOrZero L.box.hi [i.val]⟩
            ⟨getAtOrZero R.box.lo [j.val], getAtOrZero R.box.hi [j.val]⟩) acc
    | none => acc) acc

/-- The backward rules at direction `dir`: the products and ReLU, then `affineRule`. A ReLU whose
reference has no box of its width falls through to `affineRule`, which discharges the coefficient
against the ReLU's own box. -/
def backwardRule [Op.Capabilities α] (dir : BoundDirection) (G : IR.Graph)
    (P : IR.Payload α) (ibp : Array (Option (FlatBox α))) (st : State α)
    (id : Nat) (aY : FlatBox α) : IR.Operator → List IR.Ref → State α
  | ⟨_, _, .mul (s := s)⟩, [r₁, r₂] =>
      match box? ibp r₁, box? ibp r₂ with
      | some X, some Y =>
          if h : aY.dim = s.size ∧ X.dim = s.size ∧ Y.dim = s.size then
            let init : PartialCoefficients α X.dim × PartialCoefficients α Y.dim × Interval α :=
              (Tensor.full _ none, Tensor.full _ none, ⟨0, 0⟩)
            let acc := (List.finRange aY.dim).foldl (fun acc i =>
              productTerm dir acc ⟨getAtOrZero aY.box.lo [i.val], getAtOrZero aY.box.hi [i.val]⟩
                (i.cast (h.1.trans h.2.1.symm)) (i.cast (h.1.trans h.2.2.symm))
                ⟨getAtOrZero X.box.lo [i.val], getAtOrZero X.box.hi [i.val]⟩
                ⟨getAtOrZero Y.box.lo [i.val], getAtOrZero Y.box.hi [i.val]⟩) init
            applyProduct st r₁.node r₂.node acc
          else st.fail
      | _, _ => st.fail
  | ⟨_, _, .matmul (batchA := bA) (batchB := bB) (batch := b) (m := m) (n := n) (p := p) lv rv
      hl hr hA hB⟩, [r₁, r₂] =>
      let dims := matmulLayout lv rv bA bB b m n p
      match box? ibp r₁, box? ibp r₂ with
      | some L, some R =>
          if h : aY.dim = dims.outShape.size ∧ L.dim = dims.leftShape.size ∧
              R.dim = dims.rightShape.size then
            let init : PartialCoefficients α L.dim × PartialCoefficients α R.dim × Interval α :=
              (Tensor.full _ none, Tensor.full _ none, ⟨0, 0⟩)
            let acc := matmulTerms dir dims
              (fun o => some ⟨getAtOrZero aY.box.lo [o.val], getAtOrZero aY.box.hi [o.val]⟩)
              L R (matmulLayout_index_lt hl hr hA hB h.2.1 h.2.2) init
            applyProduct st r₁.node r₂.node acc
          else st.fail
      | _, _ => st.fail
  | ⟨_, _, .scaledMatmul (batchA := bA) (batchB := bB) (batch := b) (m := m) (n := n) (p := p) lv
      rv hl hr hA hB⟩, [r₁, r₂, r₃] =>
      let dims := matmulLayout lv rv bA bB b m n p
      match box? ibp r₁, box? ibp r₂, box? ibp r₃ with
      | some L, some R, some S =>
          if h : aY.dim = dims.outShape.size ∧ L.dim = dims.leftShape.size ∧
              R.dim = dims.rightShape.size ∧ S.dim = 1 then
            let W := FlatBox.matmul dims L R
            -- `s·w_o`: the coefficient of each `w_o` and the contribution to `s`.
            let init : PartialCoefficients α aY.dim × PartialCoefficients α 1 × Interval α :=
              (Tensor.full _ none, Tensor.full _ none, ⟨0, 0⟩)
            let (cw, cs, c) := (List.finRange aY.dim).foldl (fun acc o =>
              productTerm dir acc ⟨getAtOrZero aY.box.lo [o.val], getAtOrZero aY.box.hi [o.val]⟩ o 0
                ⟨getAtOrZero W.box.lo [o.val], getAtOrZero W.box.hi [o.val]⟩
                ⟨getAtOrZero S.box.lo [0], getAtOrZero S.box.hi [0]⟩) init
            let st := match PartialCoefficients.toBox? cs with
              | some B => State.addCoefficient st r₃.node B
              | none => st
            -- `w_o = Σ_k x·y`: the matrix product's terms at the coefficients of `w`.
            let acc := matmulTerms dir dims (fun o => cw.getScalar (o.cast h.1.symm)) L R
              (matmulLayout_index_lt hl hr hA hB h.2.1 h.2.2.1)
              (Tensor.full _ none, Tensor.full _ none, c)
            applyProduct st r₁.node r₂.node acc
          else st.fail
      | _, _, _ => st.fail
  | o@⟨_, _, .relu⟩, [r] =>
      match box? ibp r with
      | some X =>
          if h : aY.dim = X.dim then
            let init : PartialCoefficients α X.dim × PartialCoefficients α X.dim × Interval α :=
              (Tensor.full _ none, Tensor.full _ none, ⟨0, 0⟩)
            let acc := (List.finRange aY.dim).foldl (fun acc i =>
              reluTerm dir acc ⟨getAtOrZero aY.box.lo [i.val], getAtOrZero aY.box.hi [i.val]⟩
                (i.cast h) ⟨getAtOrZero X.box.lo [i.val], getAtOrZero X.box.hi [i.val]⟩) init
            applyProduct st r.node r.node acc
          else affineRule G P ibp st id aY o [r]
      | none => affineRule G P ibp st id aY o [r]
  | o, refs => affineRule G P ibp st id aY o refs

/-- The step of a backward sweep at node `id` with the operator rule `rule`, for a node with a
coefficient. The designated input keeps it, another input or a constant discharges it against its
box, and an operator node applies `rule` when its references all name output `0`. -/
def sweepStep (rule : State α → Nat → FlatBox α → IR.Operator →
      List IR.Ref → State α)
    (G : IR.Graph) (P : IR.Payload α) (ibp : Array (Option (FlatBox α))) (ctx : AffineContext)
    (st : State α) (id : Nat) : State α :=
  if st.failed then st else
  match st.coeffs[id]! with
  | none => st
  | some aY =>
      match G.nodes[id]? with
      | some (.input _ _) => if id = ctx.inputId then st else consumeAt ibp st id aY
      | some (.const _) =>
          match constValue? G P id >>= flatOf with
          | some v => consume st aY ⟨_, Box.point v.tensor⟩
          | none => st.fail
      | some (.op o refs) =>
          if refs.all (·.out == 0) then rule st id aY o refs.toList else st.fail
      | none => st.fail

/-- The node step of the shared rules. -/
def directedStep [Op.Capabilities α] (G : IR.Graph) (P : IR.Payload α)
    (ibp : Array (Option (FlatBox α))) (ctx : AffineContext) :
    State α → Nat → State α :=
  sweepStep (affineRule G P ibp) G P ibp ctx

/-- The node step at direction `dir`, with the product rules. -/
def backwardStep [Op.Capabilities α] (dir : BoundDirection) (G : IR.Graph)
    (P : IR.Payload α) (ibp : Array (Option (FlatBox α))) (ctx : AffineContext) :
    State α → Nat → State α :=
  sweepStep (backwardRule dir G P ibp) G P ibp ctx

/-- A reverse sweep of `step` over the nodes of `G` from the objective `obj` at node `out`, giving
the lower and upper affine forms of the coefficient it leaves at the input and its constant. It is
none when the sweep fails or the input has no box. -/
def sweep (step : State α → Nat → State α) (G : IR.Graph)
    (ctx : AffineContext) (ibp : Array (Option (FlatBox α))) (out : Nat) (obj : FlatTensor α) :
    Option (Linear α ctx.inputDim 1 × Linear α ctx.inputDim 1) := do
  if out < G.nodes.size then
    let initCoeffs :=
      (Array.replicate G.nodes.size none).set! out (some ⟨_, Box.point obj.tensor⟩)
    let init : State α := { coeffs := initCoeffs, constantLower := 0, constantUpper := 0 }
    let st := Fin.foldr G.nodes.size (fun i acc => step acc i.val) init
    if st.failed then
      none
    else
      let inputBox ← ibp[ctx.inputId]?
      let inputBox ← inputBox
      let aIn := st.coeffs[ctx.inputId]!.getD
        ⟨ctx.inputDim,
          Tensor.full (.dim ctx.inputDim .scalar) 0,
          Tensor.full (.dim ctx.inputDim .scalar) 0⟩
      inputAffines ctx.inputDim inputBox aIn st.constantLower st.constantUpper
  else
    none

end TorchLean.CROWN.Op

namespace TorchLean.CROWN.BoundDirection
open FloatLib.Numerics (Interval)
variable {α : Type} [Storage α] [Context α] [BoundOps α]

/-- The form of direction `dir` of a pair of lower and upper forms. -/
def selectForm (dir : BoundDirection) {n : Nat} (lower upper : Linear α n 1) :
    Linear α n 1 :=
  match dir with
  | .lower => lower
  | .upper => upper

end TorchLean.CROWN.BoundDirection

namespace TorchLean.CROWN.Op
open Tensor
open Graph CROWN.Directed
open FloatLib.Numerics (Interval)
variable {α : Type} [Storage α] [Context α] [BoundOps α]

variable [Op.Capabilities α]

/-- The end of direction `dir` of the value of the affine form `a` on the box `xB`. It is none when
`xB` has another size. -/
def formValue? (dir : BoundDirection) (xB : FlatBox α) {n : Nat} (a : Linear α n 1) :
    Option α :=
  if h : xB.dim = n then
    let B := FlatAffineBounds.evalOnFlatBox ⟨n, 1, a, a⟩ xB h
    some (match dir with
      | .lower => getAtOrZero B.lo [0]
      | .upper => getAtOrZero B.hi [0])
  else none

/-- Of two forms of direction `dir` the second when its value on `xB` is tighter (larger for lower
forms, smaller for upper ones), and otherwise the first. -/
def tighterForm (dir : BoundDirection) (xB? : Option (FlatBox α)) {n : Nat}
    (a b : Linear α n 1) : Linear α n 1 :=
  match xB? >>= fun xB => (Op.formValue? dir xB a).bind fun va =>
      (Op.formValue? dir xB b).map fun vb => (va, vb) with
  | some (va, vb) =>
      if (match dir with | .lower => decide (va < vb) | .upper => decide (vb < va)) then b else a
  | none => a

/-- The form of direction `dir` of `objᵀ · value(out)`, when one of its sweeps succeeds: the form
of the sweep in that direction (`backwardStep`), or of `shared`, the sweep with the shared rules
alone (`directedStep`, which discharges every product at its box), when that is tighter on the box
`input` or the directed sweep fails. -/
def objectiveForm (dir : BoundDirection) (G : IR.Graph) (P : IR.Payload α) (ctx : AffineContext)
    (ibp : Array (Option (FlatBox α))) (out : Nat) (obj : FlatTensor α)
    (input : Option (FlatBox α))
    (shared : Option (Linear α ctx.inputDim 1 × Linear α ctx.inputDim 1)) :
    Option (Linear α ctx.inputDim 1) :=
  match (sweep (backwardStep dir G P ibp ctx) G ctx ibp out obj).map
      (fun f => BoundDirection.selectForm dir f.1 f.2),
    shared.map (fun f => BoundDirection.selectForm dir f.1 f.2) with
  | some a, some b => some (Op.tighterForm dir input a b)
  | some a, none => some a
  | none, b => b

/-- The lower and the upper form of `objᵀ · value(out)` (`objectiveForm`), over one sweep with the
shared rules. -/
def objectiveForms (G : IR.Graph) (P : IR.Payload α) (ctx : AffineContext)
    (ibp : Array (Option (FlatBox α))) (out : Nat) (obj : FlatTensor α)
    (input : Option (FlatBox α)) :
    Option (Linear α ctx.inputDim 1) × Option (Linear α ctx.inputDim 1) :=
  let shared := sweep (directedStep G P ibp ctx) G ctx ibp out obj
  (objectiveForm .lower G P ctx ibp out obj input shared,
    objectiveForm .upper G P ctx ibp out obj input shared)

/-- Lower and upper affine forms of `objᵀ · value(out)` from `objectiveForms`, choosing on
the input's box `ibp[ctx.inputId]`. It is none when either form is missing. -/
def backwardObjective? (G : IR.Graph) (P : IR.Payload α) (ctx : AffineContext)
    (ibp : Array (Option (FlatBox α))) (out : Nat) (obj : FlatTensor α) :
    Option (Linear α ctx.inputDim 1 × Linear α ctx.inputDim 1) :=
  match objectiveForms G P ctx ibp out obj (ibp[ctx.inputId]?).join with
  | (some l, some u) => some (l, u)
  | _ => none

/-- Lower and upper affine forms of `C · value(out)`, one pair per row of the matrix objective `C`,
from `backwardObjective?` of each row. It is none when `C`'s width is not the size of node `out` or
the sweeps of a row fail. -/
def affineBounds? (G : IR.Graph) (P : IR.Payload α) (ctx : AffineContext)
    (ibp : Array (Option (FlatBox α))) (out : Nat) {k n : Nat} (C : Tensor α [k, n]) :
    Option (FlatAffineBounds α) := do
  let outDim ← IR.Graph.outputSize? G out
  guard (n = outDim)
  let rows ← Tensor.sequenceFinM fun (i : Fin k) =>
    backwardObjective? G P ctx ibp out
        ⟨n, Tensor.ofFn fun j => Tensor.get2 C i j⟩
  pure
    { inDim := ctx.inputDim
      outDim := k
      affine.lo :=
        { weight := Tensor.ofCoordFn fun (i, j, _) => Tensor.get2 (rows i).1.weight 0 j
          bias := Tensor.ofFn fun i => Tensor.getScalar (rows i).1.bias 0 }
      affine.hi :=
        { weight := Tensor.ofCoordFn fun (i, j, _) => Tensor.get2 (rows i).2.weight 0 j
          bias := Tensor.ofFn fun i => Tensor.getScalar (rows i).2.bias 0 } }

/-- Affine bounds of node `out`: `affineBounds?` at the identity objective, or the constant forms of
the node's box when that fails. -/
def nodeBounds? (G : IR.Graph) (P : IR.Payload α) (ctx : AffineContext)
    (ibp : Array (Option (FlatBox α))) (out : Nat) : Option (FlatAffineBounds α) := do
  let outDim ← IR.Graph.outputSize? G out
  match affineBounds? G P ctx ibp out
      (Tensor.eye outDim) with
  | some bounds => pure bounds
  | none =>
    let box ← (ibp[out]?).join
    pure (FlatAffineBounds.const ctx.inputDim box.dim box.box.lo box.box.hi)

/-- The node of graph output `i` and the context of graph input `0` with box `xB`. It is an error
when the graph has no output `i` or no input `0`, or output `i` names an output other than `0`. -/
def outputContext (G : IR.Graph) (xB : FlatBox α) (i : Nat) :
    Except String (Nat × AffineContext) := do
  let some r := G.outputs[i]?
    | throw s!"graph output {i} is out of bounds for {G.outputs.size} outputs"
  unless r.out == 0 do throw s!"graph output {i} reads output {r.out} of node {r.node}"
  let some inputId := inputId? G 0 | throw "the graph has no input 0"
  pure (r.node, { inputId, inputDim := xB.dim })

/-- The box of `objᵀ · value` at graph output `i` (by default `0`) with the box `xB` at graph input
`0` over the table `ibp`. The forms of `objectiveForms` over `ibp` chosen on `xB`, or for a
direction without one the objective on the output's box, are evaluated on `xB` and met with the
objective on the output's box. It is an error without an interval box at the output, when the
objective does not fit it, or when the two bounds of the objective are disjoint. The box bounds the
objective only over a table whose boxes enclose the values (`objectiveBox?_of_run`), since the meet
takes the output's box as given: on the scalar identity graph with `xB = [0, 1]` and the objective
`1`, the box `[0, 0]` at the output gives `[0, 0]`, which excludes the value `1`. The query
`backwardObjectiveBox?` reads it over a table built from `xB`, whose boxes enclose the run. -/
@[noinline, nospecialize]
def objectiveBox? (G : IR.Graph) (P : IR.Payload α) (ibp : Array (Option (FlatBox α)))
    (xB : FlatBox α) (obj : FlatTensor α) (i : Nat := 0) : Except String (FlatBox α) := do
  let (out, ctx) ← outputContext G xB i
  let (lo, hi) := objectiveForms G P ctx ibp out obj (some xB)
  let lo := lo <|> outputBoxBound .lower ibp out ctx.inputDim obj
  let hi := hi <|> outputBoxBound .upper ibp out ctx.inputDim obj
  let B ← match lo, hi with
    | some lower, some upper =>
        AffineBounds.evalObjective ⟨ctx.inputDim, 1, lower, upper⟩ xB
          ctx.inputDim
    | _, _ => throw "CROWN backward objective failed"
  let some I := (ibp[out]?).join | throw s!"no interval box at node {out}"
  match consumeBox .lower obj I, consumeBox .upper obj I with
  | some l, some u =>
      match B.combine .meet ⟨1, Tensor.full [1] l, Tensor.full [1] u⟩ with
      | .ok C => return C
      | .error (.mismatch _ _) => throw "the objective's box has more than one entry"
      | .error .unordered =>
          throw s!"the objective's CROWN and interval bounds at node {out} are disjoint or NaN"
  | _, _ => throw s!"objective of {obj.shape} entries on the interval box of node {out} ({I.dim})"

variable [NonlinearBoundOps α]

/-- The CROWN box of graph output `i` (by default `0`) with the box `xB` at graph input `0`:
interval propagation, then `nodeBounds?` evaluated on `xB`, met with the output's interval box
(`meetWith`: an error without one of the right size or when the two are disjoint). -/
@[noinline, nospecialize]
def outputBoxCROWN? (G : IR.Graph) (P : IR.Payload α) (xB : FlatBox α) (i : Nat := 0) :
    Except String (FlatBox α) := do
  let (out, ctx) ← outputContext G xB i
  let ibp := runIBP G P (inputSeeds G [xB])
  let bounds := (Array.replicate G.nodes.size none).set! out (nodeBounds? G P ctx ibp out)
  meetWith ibp out (← AffineBounds.evalOutputAt bounds xB out ctx.inputDim)

/-- The box of node `id` in full CROWN from the boxes `tbl` of the nodes before it: the interval
rule on `tbl` (`step?` at `ibp?`), met with the supplied box `ibp[id]` when there is one. At an
operator node it is also met with the node's affine bounds at the identity objective
(`affineBounds?` over `tbl` and that box), evaluated on `xB`. A meet that gives no box keeps the
box before it (`meetOption`). -/
def crownStep (G : IR.Graph) (P : IR.Payload α) (ctx : AffineContext)
    (seeds : Nat → Option (FlatBox α)) (ibp : Array (Option (FlatBox α))) (xB : FlatBox α)
    (tbl : Array (Option (FlatBox α))) (id : Nat) : Option (FlatBox α) := do
  let B := meetOption (ibp[id]?).join (← step? G P (ibp? G P) seeds tbl id)
  match G.nodes[id]? with
  | some (.op _ _) =>
      let C := affineBounds? G P ctx (tbl.push (some B)) id
        (Tensor.eye B.dim)
      pure
          (meetOption (C.bind fun b =>
          (AffineBounds.evalOutputAt #[some b] xB 0 ctx.inputDim).toOption)
        B)
  | _ => pure B

/-- Full CROWN: the box of every node by `crownStep`, in order, from the seeds, the enclosing
table `ibp` and the box `xB` of the designated input. -/
@[noinline, nospecialize]
def crownBoxes (G : IR.Graph) (P : IR.Payload α) (ctx : AffineContext)
    (seeds : Nat → Option (FlatBox α)) (ibp : Array (Option (FlatBox α))) (xB : FlatBox α) :
    Array (Option (FlatBox α)) :=
  tabulate (crownStep G P ctx seeds ibp xB) G.nodes.size

/-- The tables of node boxes of `G` with payload `P` and the box `xB` at graph input `0` that the
backward objective query reads: the boxes of interval propagation (`runIBP` on `inputSeeds G [xB]`),
and the boxes of full CROWN (`crownBoxes`) at graph input `0` over such a table. Each box of such a
table encloses its node's value in a successful real run (`IntervalTable.Built.encloses` in
`Op.BackwardRun`). -/
inductive IntervalTable.Built (G : IR.Graph) (P : IR.Payload α) (xB : FlatBox α) :
    Array (Option (FlatBox α)) → Prop
  | ibp : Built G P xB (runIBP G P (inputSeeds G [xB]))
  | crown {ibp : Array (Option (FlatBox α))} {inputId : Nat} (h : Built G P xB ibp)
      (hid : inputId? G 0 = some inputId) :
      Built G P xB (crownBoxes G P { inputId, inputDim := xB.dim } (inputSeeds G [xB]) ibp xB)

/-- A table of node boxes of `G` with payload `P` and the box `xB` at graph input `0`, built by
interval propagation or full CROWN from that box (`IntervalTable.Built`). -/
structure IntervalTable (G : IR.Graph) (P : IR.Payload α) (xB : FlatBox α) where
  /-- The box of each node, if any. -/
  boxes : Array (Option (FlatBox α))
  /-- How the boxes were built. -/
  built : IntervalTable.Built G P xB boxes

/-- The table of interval propagation from the box `xB` at graph input `0`. -/
def IntervalTable.ibp (G : IR.Graph) (P : IR.Payload α) (xB : FlatBox α) :
    IntervalTable G P xB :=
  ⟨_, .ibp⟩

/-- The table of full CROWN at graph input `0` over the table `T`. It is an error when the graph
has no input `0`. -/
def IntervalTable.crown {G : IR.Graph} {P : IR.Payload α} {xB : FlatBox α}
    (T : IntervalTable G P xB) : Except String (IntervalTable G P xB) :=
  match h : inputId? G 0 with
  | some _ => pure ⟨_, .crown T.built h⟩
  | none => throw "the graph has no input 0"

/-- Per row, of the lower forms of `a` and `b` the one with the larger value on `xB`, and of the
upper forms the one with the smaller value, with `a`'s on a tie. It is `a` when the two have
different sizes or `xB` does not have their input's size. Mixing rows gives a bound, since every row
of either is one. -/
def tighterRows (xB : FlatBox α) (a b : FlatAffineBounds α) : FlatAffineBounds α :=
  if h : xB.dim = a.inDim ∧ xB.dim = b.inDim ∧ a.outDim = b.outDim then
    let ea := a.evalOnFlatBox xB h.1
    let eb := b.evalOnFlatBox xB h.2.1
    let lo (i : Nat) : Bool := decide (getAtOrZero ea.lo [i] < getAtOrZero eb.lo [i])
    let hi (i : Nat) : Bool := decide (getAtOrZero eb.hi [i] < getAtOrZero ea.hi [i])
    { a with
      affine.lo :=
        { weight := Tensor.ofCoordFn fun (i, j, _) =>
            if lo i.val then getAtOrZero b.affine.lo.weight [i.val, j.val]
            else Tensor.get2 a.affine.lo.weight i j
          bias := Tensor.ofFn fun i => if lo i.val then getAtOrZero b.affine.lo.bias [i.val]
            else a.affine.lo.bias.getScalar i }
      affine.hi :=
        { weight := Tensor.ofCoordFn fun (i, j, _) =>
            if hi i.val then getAtOrZero b.affine.hi.weight [i.val, j.val]
            else Tensor.get2 a.affine.hi.weight i j
          bias := Tensor.ofFn fun i => if hi i.val then getAtOrZero b.affine.hi.bias [i.val]
            else a.affine.hi.bias.getScalar i } }
  else a

/-- Affine bounds of every node over the boxes of `crownBoxes`: the identity at the designated
input, the constant forms of a constant's value and of another input's box, and at an operator
node, per row, the tighter on `xB` of `nodeBounds?` and the constant forms of the node's box. -/
@[noinline, nospecialize]
def runCROWN (G : IR.Graph) (P : IR.Payload α) (ctx : AffineContext)
    (seeds : Nat → Option (FlatBox α)) (ibp : Array (Option (FlatBox α))) (xB : FlatBox α) :
    Array (Option (FlatAffineBounds α)) :=
  let boxes := crownBoxes G P ctx seeds ibp xB
  (Array.range G.nodes.size).map fun (id : Nat) =>
    match (G.nodes[id]? : Option IR.Node) with
    | some (.input _ _) =>
        if id = ctx.inputId then some (FlatAffineBounds.identity ctx.inputDim)
        else (boxes[id]?).join.map fun B =>
          FlatAffineBounds.const ctx.inputDim B.dim B.box.lo B.box.hi
    | some (.const _) =>
        (constValue? G P id >>= flatOf).map fun v =>
            FlatAffineBounds.const ctx.inputDim v.shape v.tensor v.tensor
    | some (.op _ _) =>
        match nodeBounds? G P ctx boxes id, (boxes[id]?).join with
        | some b, some B =>
            some (tighterRows xB b (FlatAffineBounds.const ctx.inputDim B.dim B.box.lo B.box.hi))
        | b, _ => b
    | none => none

/-- The box of `objᵀ · value` at graph output `i` (by default `0`) with the box `xB` at graph input
`0` and a table `T` built from that box: `objectiveBox?` over the boxes of `T`. -/
def backwardObjectiveBox? {G : IR.Graph} {P : IR.Payload α} {xB : FlatBox α}
    (T : IntervalTable G P xB) (obj : FlatTensor α) (i : Nat := 0) :
    Except String (FlatBox α) :=
  objectiveBox? G P T.boxes xB obj i

/-! ## Forward pass -/

omit [Op.Capabilities α] [NonlinearBoundOps α] in
/-- The constant forms of node `id`'s box. -/
def boxBounds? (ibp : Array (Option (FlatBox α))) (ctx : AffineContext) (id : Nat) :
    Option (FlatAffineBounds α) :=
  (ibp[id]?).join.map fun B => FlatAffineBounds.const ctx.inputDim B.dim B.box.lo B.box.hi

omit [Op.Capabilities α] [NonlinearBoundOps α] in
/-- The forward affine bounds of ReLU from the reference's bounds `xin`, its box `preB`, the slopes
`alpha` and the phases `phases` of node `id`: the relaxations of the node's phases (`ReLU.phases?`,
every neuron `unstable` when it has none) with its slopes (`ReLU.slopes?`) propagated through
`xin`, and `none` when the slopes are not a vector of the box's width in `[0, 1]` or the phases are
not one per neuron, each consistent with its interval. -/
def reluBounds? (alpha : Array (Option (FlatTensor α)))
    (phases : Array (Option (Array ReLU.Phase))) (id : Nat) (xin : FlatAffineBounds α)
    (preB : FlatBox α) : Option (FlatAffineBounds α) :=
  if hout : xin.outDim = preB.dim then do
    let αt ← ReLU.slopes? alpha id preB
    let ph ← ReLU.phases? phases id preB
    some ⟨xin.inDim, preB.dim,
      ReLU.propagateAffine (ReLU.phaseRelaxLowerVector preB.box.lo preB.box.hi αt ph)
        (Linear.castOutput hout xin.affine.lo),
      ReLU.propagateAffine (ReLU.phaseRelaxUpperVector preB.box.lo preB.box.hi ph)
        (Linear.castOutput hout xin.affine.hi)⟩
  else none

omit [Op.Capabilities α] [NonlinearBoundOps α] in
/-- The forward affine bounds of operator `o` at node `id` on references `refs`, from their bounds
in `cert`, the interval table `ibp`, the slopes `alpha` and the phases `phases`. Parent bounds
whose output count is not the size the operator reads (its input size at a linear layer, a reshape
or a sum, the width of the parent's box at a ReLU) give `none`, except at a sum, which takes the
constant forms of the node's box. -/
def alphaRule? (G : IR.Graph) (P : IR.Payload α) (ibp : Array (Option (FlatBox α)))
    (alpha : Array (Option (FlatTensor α))) (phases : Array (Option (Array ReLU.Phase)))
    (cert : Array (Option (FlatAffineBounds α))) (ctx : AffineContext) (id : Nat) :
    IR.Operator → List IR.Ref → Option (FlatAffineBounds α)
  | ⟨_, _, .detach⟩, [r] => (cert[r.node]?).join
  | ⟨_, _, .linear (lead := L) (inDim := n) (outDim := m)⟩, [rW, rb, rx] => do
      let W ← constAt? G P rW (.value [m, n])
      let b ← constAt? G P rb (.value [m])
      let xin ← (cert[rx.node]?).join
      if hout : xin.outDim = L.size * n then
        some (FlatAffineBounds.linearRows L.size W b xin hout)
      else none
  | ⟨_, _, .relu⟩, [r] => do
      let xin ← (cert[r.node]?).join
      let preB ← box? ibp r
      reluBounds? alpha phases id xin preB
  | ⟨_, _, .reduce (s := s) .sum dims keepdim _⟩, [r] => do
      let xin ← (cert[r.node]?).join
      if hn : xin.outDim = s.size then
        some (FlatAffineBounds.linear (n := s.size) (m := (s.reduce dims keepdim).size)
          (sumMatrix dims keepdim) (Tensor.full (.dim _ .scalar) 0) xin hn)
      else boxBounds? ibp ctx id
  | ⟨_, _, .reshape (t := t) _⟩, [r] => do
      let xin ← (cert[r.node]?).join
      if hout : xin.outDim = t.size then
        some { inDim := xin.inDim, outDim := t.size
               affine.lo := Linear.castOutput (n := xin.inDim) (m := xin.outDim) (m' := t.size) hout
                 xin.affine.lo
               affine.hi := Linear.castOutput (n := xin.inDim) (m := xin.outDim) (m' := t.size) hout
                 xin.affine.hi }
      else none
  | ⟨_, _, .matmul ..⟩, _ | ⟨_, _, .custom ..⟩, _ => none
  | _, _ => boxBounds? ibp ctx id

omit [Op.Capabilities α] [NonlinearBoundOps α] in
/-- The forward affine bounds of node `id`: the identity at the designated input, the constant forms
of a constant, and the operator's rule at an operator node whose references all name output `0`. -/
def alphaStep? (G : IR.Graph) (P : IR.Payload α) (ibp : Array (Option (FlatBox α)))
    (alpha : Array (Option (FlatTensor α))) (phases : Array (Option (Array ReLU.Phase)))
    (cert : Array (Option (FlatAffineBounds α))) (ctx : AffineContext) (id : Nat) :
    Option (FlatAffineBounds α) :=
  match G.nodes[id]? with
  | some (.input _ _) => if id = ctx.inputId then
      some (FlatAffineBounds.identity ctx.inputDim) else none
  | some (.const _) =>
      (constValue? G P id >>= flatOf).map fun v =>
          FlatAffineBounds.const ctx.inputDim v.shape v.tensor v.tensor
  | some (.op o refs) =>
      if refs.all (·.out == 0) then alphaRule? G P ibp alpha phases cert ctx id o refs.toList
      else none
  | none => none

omit [BoundOps α] [Op.Capabilities α] [NonlinearBoundOps α] in
/-- The ReLU phases the interval table justifies, per node. -/
def inferredPhases (G : IR.Graph) (ibp : Array (Option (FlatBox α))) :
    Array (Option (Array ReLU.Phase)) :=
  (List.range G.nodes.size).toArray.map fun (id : Nat) =>
    match G.nodes[id]? with
    | some (.op o refs) =>
        match o, refs.toList with
        | ⟨_, _, .relu⟩, [r] =>
            (box? ibp r).map fun B => (List.finRange B.dim).toArray.map fun i =>
              ReLU.Phase.ofBounds (B.box.lo.getScalar i) (B.box.hi.getScalar i)
        | _, _ => none
    | _ => none

end TorchLean.CROWN.Op

namespace TorchLean.CROWN.Op

open Graph

/-! ### The α-CROWN forward pass at an ordered field -/

variable {α : Type} [Storage α] [Field α] [LinearOrder α] [IsStrictOrderedRing α]
  {context : Context α} [@LawfulContext α context.toAlgebraic _ _ _] [BoundOps α]

/-- The forward pass with the phases `ibp` justifies and the default slopes. The forward rules
reassociate the scalar's own arithmetic, so the pass asks for the evidence `LawfulContext α` that
`Context α` computes in an ordered field, division included. In binary32, for instance,
`FlatAffineBounds.linear` rounds to nearest, and on `[-M, M]`, with `M` the largest finite value,
`u - l` overflows and the ReLU's upper line is `0`, below `relu M = M`; a rounded scalar runs the
backward pass `outputBoxCROWN?` instead. -/
def runAlphaCROWN (G : IR.Graph) (P : IR.Payload α) (ctx : AffineContext)
    (ibp : Array (Option (FlatBox α))) :
    Array (Option (FlatAffineBounds α)) :=
  let alpha := Array.replicate G.nodes.size none
  let phases := inferredPhases G ibp
  tabulate (fun cert id => alphaStep? G P ibp alpha phases cert ctx id) G.nodes.size

/-- The phased α-CROWN box of graph output `i` with the box `xB` at graph input `0`: the forward
pass evaluated on `xB`, met with the output's interval box (`meetWith`). It asks for the evidence
`LawfulContext α` of `runAlphaCROWN`. No theorem covers this box itself. -/
@[noinline, nospecialize]
def outputBoxAlphaCROWN? [Op.Capabilities α] [NonlinearBoundOps α]
    (G : IR.Graph) (P : IR.Payload α) (xB : FlatBox α) (i : Nat) :
    Except String (FlatBox α) := do
  let (out, ctx) ← outputContext G xB i
  let ibp := runIBP G P (inputSeeds G [xB])
  meetWith ibp out
    (← AffineBounds.evalOutputAt (runAlphaCROWN (context := context) G P ctx ibp)
        xB out ctx.inputDim)

end TorchLean.CROWN.Op
