/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Affine.Real
public import TorchLean.Verify.CROWN.FlatBox.Backward.Real
public import TorchLean.Verify.CROWN.Op.Directed
public import TorchLean.Verify.CROWN.Op.ExecCROWN
public import TorchLean.Tensor.AdjacentSwap.Adjoint
public import TorchLean.Tensor.Reduce.Fibers
public import TorchLean.NN.Op.Select
import TorchLean.NN.Conv.Index

/-!
# Soundness of the backward sweep on operator graphs

At a lawful scalar, a reverse sweep of `Op.ExecCROWN` bounds the objective `obj · v out` at a real
point of the graph (`GraphPoint`). `sweep_bound` carries the directional invariant
`BoundDirection.SweepInvariant` from the output down to the input when the rule of every node is
sound in that direction (`RuleSound`), and `sweep_encloses` takes both directions.
`affineRule_sound` proves the shared rules sound at every operator, given the real equation of each
node (`Equation`). At a convolution the transposed convolution `convBackward?`, rounded outward,
encloses the adjoint of the real one (`convBackward?_sound`). `directedSweep_encloses` is the
resulting bound for `directedStep`. The meet lemmas (`meetOption_encloses`, `meetWith_encloses`)
cover the intersection with the box of a node, through `FlatBox.meet_encloses`.

We proved `sweep_bound` by hand, following the proof of Theorem 1 in Xu et al. (2020,
arXiv:2002.12920, App. B.1). The sweep keeps their Eq. (3) over the pending nodes (`Represents`:
real coefficients inside the stored intervals and a real constant) from the objective down to the
input. Their proof numbers the nodes in topological order, and `GraphPoint` asks the same (`topo`).
That premise is what lets a sweep in decreasing index order stand in for their BFS.
-/

@[expose] public section

open FloatLib.Numerics (Interval)
open TorchLean.Shape.Coord (linearize linearize_unlinearize unlinearize)
open TorchLean.Shape (size_append)
open TorchLean.Shape.Coord (unlinearize_linearize)
open TorchLean.Shape (size size_cons)
open TorchLean.Shape (size_nil)

namespace TorchLean.CROWN.Op

open Conv Tensor
open Graph
open CROWN.Directed

section Lawful

open Shape (Coord)

variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]

local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A box met with a box `I` when there is one (`meetOption`) encloses what both enclose. -/
theorem meetOption_encloses {I : Option (FlatBox α)} {B : FlatBox α} {n : Nat} {f : Nat → ℝ}
    (hB : RowEncloses B n f) (hI : ∀ J, I = some J → RowEncloses J n f) :
    RowEncloses (meetOption I B) n f := by
  cases I with
  | none => exact hB
  | some J =>
    simp only [meetOption]
    split
    · next C hC => exact FlatBox.meet_encloses (hI J rfl) hB hC
    · exact hB

/-- A box that `meetWith` returns encloses what both its argument and the node's box enclose. -/
theorem meetWith_encloses {ibp : Array (Option (FlatBox α))} {id : Nat} {B B' : FlatBox α}
    {n : Nat} {f : Nat → ℝ} (h : meetWith ibp id B = .ok B') (hB : RowEncloses B n f)
    (hI : ∀ I, (ibp[id]?).join = some I → RowEncloses I n f) : RowEncloses B' n f := by
  unfold meetWith at h
  split at h
  · next I hI' =>
    split at h
    · next C hC =>
      obtain rfl := Except.ok.inj h
      exact FlatBox.meet_encloses hB (hI I hI') hC
    all_goals simp [throw, throwThe, MonadExceptOf.throw] at h
  · simp [throw, throwThe, MonadExceptOf.throw] at h

/-! ## The reverse sweep -/

/-- A real point of an operator graph for the backward sweep, with widths `dims` and coordinates `v`
per node. The designated input is an input node, and `dims` gives it the width `ctx.inputDim` of
the affine forms, which need not be the size of its declared port shape. Every reference names an
earlier node, every box of `ibp` encloses its node's coordinates, and at every constant node whose
rounded value has a flat tensor the point has that tensor's width and the reals of its entries. A
constant whose value has no flat tensor gets no such equation, but its box in `ibp`, if it has one,
encloses its coordinates like every other box. The real equations of the operator nodes are
separate premises (`Equation`, `ProductEquation`). -/
structure GraphPoint (G : IR.Graph) (P : IR.Payload α) (ibp : Array (Option (FlatBox α)))
    (ctx : AffineContext) (dims : Nat → Nat) (v : Nat → Nat → ℝ) : Prop where
  /-- The designated input is an input node. -/
  input_node : ∃ k p, G.nodes[ctx.inputId]? = some (.input k p)
  /-- `dims` gives the designated input the width of the affine forms. -/
  input_dim : dims ctx.inputId = ctx.inputDim
  /-- Every reference names an earlier node. -/
  topo : IR.Graph.TopologicallySorted G
  /-- Every box of the table encloses its node's coordinates. -/
  ibp_encloses : ∀ id B, (ibp[id]?).join = some B → RowEncloses B (dims id) (v id)
  /-- At a constant node whose rounded value has a flat tensor `c`, the point has the width of `c`
  and the reals of its entries. -/
  const_eq : ∀ id (c : FlatTensor α), (constValue? G P id >>= flatOf) = some c →
    dims id = c.shape ∧ ∀ i : Fin c.shape, v id i.val = value (getAtOrZero c.tensor [i.val])

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.BoundDirection
open TorchLean.CROWN.Directed
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The sweep invariant in direction `dir`: the state fails, or it has a table of size `size` and
represents a value that bounds `z` in direction `dir` over the pending nodes. The pending nodes
(`pending`) are those below `k` and the designated input `input`, even when its index is at least
`k`. -/
def SweepInvariant (dir : BoundDirection) (dims : Nat → Nat) (v : Nat → Nat → ℝ)
    (input size k : Nat)
    (z : ℝ) (st : State α) : Prop :=
  ∃ z', BoundDirection.Bounds dir z' z ∧ Directed.SweepInvariant dims v input size k z' st

end TorchLean.CROWN.BoundDirection

namespace TorchLean.CROWN.BoundDirection.SweepInvariant
open TorchLean.CROWN.Directed
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The sweep invariant at `z` gives the directed invariant at `z`, in either direction. -/
theorem of_eq {dir : BoundDirection} {dims : Nat → Nat} {v : Nat → Nat → ℝ}
    {input size k : Nat} {z : ℝ} {st : State α}
    (h : Directed.SweepInvariant dims v input size k z st) :
    BoundDirection.SweepInvariant dir dims v input size k z st :=
  ⟨z, BoundDirection.Bounds.refl dir z, h⟩

/-- The directed invariant at `z'` gives it at every `z` that `z'` bounds in direction `dir`. -/
theorem mono {dir : BoundDirection} {dims : Nat → Nat} {v : Nat → Nat → ℝ}
    {input size k : Nat} {z' z : ℝ} {st : State α} (hb : BoundDirection.Bounds dir z' z)
    (h : BoundDirection.SweepInvariant dir dims v input size k z' st) :
    BoundDirection.SweepInvariant dir dims v input size k z st :=
  let ⟨w, hw, h⟩ := h
  ⟨w, hw.trans hb, h⟩

end TorchLean.CROWN.BoundDirection.SweepInvariant

namespace TorchLean.CROWN.Op
open Conv Tensor
open Graph
open CROWN.Directed
section Lawful
open Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A backward rule is sound in direction `dir` at node `id` of the point `(dims, v)` with
designated input `input` when it keeps the sweep invariant there. The node must be an operator
node whose references all name output `0`, and the state must have the node in its table and
represent `z` with the node discharged. On a coefficient box that encloses `a`, the rule then
fails or gives a state with a table of the same size that represents a value bounding
`z + a · v id` in direction `dir`. -/
def RuleSound (dir : BoundDirection) (G : IR.Graph) (rule : State α → Nat →
      FlatBox α → IR.Operator → List IR.Ref → State α)
    (dims : Nat → Nat) (v : Nat → Nat → ℝ) (input id : Nat) : Prop :=
  ∀ o refs, G.nodes[id]? = some (.op o refs) → (∀ r ∈ refs.toList, r.out = 0) →
    ∀ (st : State α) (z : ℝ) (aY : FlatBox α) (a : Nat → ℝ),
      id < st.coeffs.size → Represents dims v input id st z → RowEncloses aY (dims id) a →
      BoundDirection.SweepInvariant dir dims v input st.coeffs.size id
          (z + Directed.dot (dims id) a (v id))
        (rule st id aY o refs.toList)

/-- Passing the designated input keeps the represented objective. -/
theorem represents_input {dims : Nat → Nat} {v : Nat → Nat → ℝ} {input : Nat}
    {st : State α} {z : ℝ} (h : Represents dims v input (input + 1) st z) :
    Represents dims v input input st z := by
  obtain ⟨f, c, hs, hz⟩ := h
  exact ⟨f, c, hs, (frontier_input input f c).symm.trans hz⟩

/-- Discharging a coefficient against the box of node `id` fails or adds the node's term. -/
theorem consumeAt_sound {G : IR.Graph} {P : IR.Payload α}
    {ibp : Array (Option (FlatBox α))} {ctx : AffineContext} {dims : Nat → Nat}
    {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v) {input k id : Nat}
    {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    {aY : FlatBox α} {a : Nat → ℝ} (ha : RowEncloses aY (dims id) a) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims id) a (v id))
      (consumeAt ibp st id aY) := by
  unfold consumeAt
  split
  · next B hB =>
    rcases represents_consume h ha (hG.ibp_encloses id B hB) with hf | hr
    · exact Or.inl hf
    · exact Or.inr ⟨consume_size .., hr⟩
  · exact Or.inl rfl

/-- One step of a backward sweep with a rule sound in direction `dir` keeps the sweep invariant
in that direction. -/
theorem sweepStep_preserves (dir : BoundDirection) {G : IR.Graph} {P : IR.Payload α}
    {ibp : Array (Option (FlatBox α))} {ctx : AffineContext} {dims : Nat → Nat}
    {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v)
    {rule : State α → Nat → FlatBox α → IR.Operator → List IR.Ref →
      State α} {k : Nat} (hrule : RuleSound dir G rule dims v ctx.inputId k)
    (hk : k < G.nodes.size) {z : ℝ} {st : State α}
    (h : BoundDirection.SweepInvariant dir dims v ctx.inputId G.nodes.size (k + 1) z st) :
    BoundDirection.SweepInvariant dir dims v ctx.inputId G.nodes.size k z
        (sweepStep rule G P ibp ctx st k) := by
  obtain ⟨z, hb, h⟩ := h
  refine BoundDirection.SweepInvariant.mono hb ?_
  rcases h with hf | ⟨hsize, hrep⟩
  · exact .of_eq (Or.inl (by simp [sweepStep, hf]))
  have hks : k < st.coeffs.size := hsize ▸ hk
  obtain ⟨j₀, p₀, hin⟩ := hG.input_node
  unfold sweepStep
  split
  · next hf => exact .of_eq (Or.inl hf)
  split
  · next hnone =>
    refine .of_eq (Or.inr ⟨hsize, ?_⟩)
    by_cases hki : k = ctx.inputId
    · subst hki
      exact represents_input hrep
    · exact represents_drop_none hrep hki hks hnone
  · next aY hsome =>
    have hne : ∀ n, G.nodes[k]? = some n → (∀ j p, n ≠ .input j p) → k ≠ ctx.inputId := by
      rintro n hn hni rfl
      exact hni j₀ p₀ (Option.some.inj (hn.symm.trans hin))
    split
    · next j p hn =>
      split
      · next hki =>
        subst hki
        exact .of_eq (Or.inr ⟨hsize, represents_input hrep⟩)
      · next hki =>
        obtain ⟨a, ha, hrep'⟩ := represents_drop_some hrep hki hks hsome
        exact .of_eq (by simpa only [hsize, sub_add_cancel] using consumeAt_sound hG hrep' ha)
    · next p hn =>
      have hki := hne _ hn (fun _ _ h => by cases h)
      obtain ⟨a, ha, hrep'⟩ := represents_drop_some hrep hki hks hsome
      split
      · next c hc =>
        obtain ⟨hd, hv⟩ := hG.const_eq k c hc
        have hx : RowEncloses ⟨_, Box.point c.tensor⟩ (dims k) (v k) := by
          refine ⟨hd.symm, fun i => ?_⟩
          have := hv ⟨i.val, hd ▸ i.isLt⟩
          simp only [Box.point] at this ⊢
          rw [this]
          exact ⟨le_rfl, le_rfl⟩
        rcases represents_consume hrep' ha hx with hf | hr
        · exact .of_eq (Or.inl hf)
        · exact .of_eq (Or.inr ⟨by simpa using hsize, by simpa only [sub_add_cancel] using hr⟩)
      · exact .of_eq (Or.inl rfl)
    · next o refs hn =>
      have hki := hne _ hn (fun _ _ h => by cases h)
      obtain ⟨a, ha, hrep'⟩ := represents_drop_some hrep hki hks hsome
      split
      · next hall =>
        have h0 : ∀ r ∈ refs.toList, r.out = 0 := by
          intro r hr
          have hr' : r ∈ refs := by simpa using hr
          obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem hr'
          simpa using Array.all_eq_true.mp hall i hi
        simpa only [hsize, sub_add_cancel] using hrule o refs hn h0 st _ aY a hks hrep' ha
      · exact .of_eq (Or.inl rfl)
    · exact .of_eq (Or.inl rfl)

/-- The real value of the objective at the point: `obj · v out`. -/
def objectiveValue (dims : Nat → Nat) (v : Nat → Nat → ℝ) (out : Nat) (obj : FlatTensor α) : ℝ :=
  Directed.dot (dims out) (fun i => value (getAtOrZero obj.tensor [i])) (v out)

/-- If its rule is sound in direction `dir` at every node, a backward sweep bounds the objective
`obj · v out` at the point in that direction by the value of its form of direction `dir` at the
input's coordinates. -/
theorem sweep_bound (dir : BoundDirection) {G : IR.Graph} {P : IR.Payload α}
    {ibp : Array (Option (FlatBox α))} {ctx : AffineContext} {dims : Nat → Nat}
    {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v)
    {rule : State α → Nat → FlatBox α → IR.Operator → List IR.Ref →
      State α}
    (hrule : ∀ k, k < G.nodes.size → RuleSound dir G rule dims v ctx.inputId k)
    {out : Nat} {obj : FlatTensor α} (hobj : obj.shape = dims out)
    {lower upper : Linear α ctx.inputDim 1}
    (h : sweep (sweepStep rule G P ibp ctx) G ctx ibp out obj = some (lower, upper)) :
    BoundDirection.Bounds dir
        (affineValue (BoundDirection.selectForm dir lower upper) (fun i => v ctx.inputId i.val))
      (objectiveValue dims v out obj) := by
  unfold sweep at h
  split at h
  · next hout =>
    have hinit := initial_represents dims v ctx.inputId G.nodes.size out hout obj hobj
    have hfin := reverseSweep_preserves (sweepStep rule G P ibp ctx)
      (fun k st => BoundDirection.SweepInvariant dir dims v ctx.inputId G.nodes.size k
        (objectiveValue dims v out obj) st) G.nodes.size
      (fun k hk st hst => sweepStep_preserves dir hG (hrule k hk) hk hst) G.nodes.size le_rfl _
      (.of_eq hinit)
    rw [List.foldl_reverse, ← Fin.foldr_eq_finRange_foldr] at hfin
    dsimp only at h
    generalize Fin.foldr G.nodes.size (fun i acc => sweepStep rule G P ibp ctx acc i.val) _ = st
      at h hfin
    split at h
    · cases h
    · next hnf =>
      obtain ⟨z, hb, hfin⟩ := hfin
      rcases hfin with hf | ⟨hsize, f, c, hs, hz⟩
      · simp [hf] at hnf
      cases hI : ibp[ctx.inputId]? with
      | none => simp [hI] at h
      | some I? =>
        cases I? with
        | none => simp [hI] at h
        | some I =>
          simp only [hI, Option.bind_eq_bind, Option.bind_some] at h
          obtain ⟨j₀, p₀, hin⟩ := hG.input_node
          have hlt : ctx.inputId < st.coeffs.size := by
            rw [hsize]; exact (Array.getElem?_eq_some_iff.mp hin).1
          have ha := inputRow_encloses hs ctx.inputId ctx.inputDim hlt hG.input_dim
          have hx := hG.ibp_encloses ctx.inputId I (by simp [hI])
          rw [hG.input_dim] at hx
          rw [frontier_zero, hG.input_dim] at hz
          rw [← hz] at hb
          have hlu := inputAffines_row_encloses hx ha hs.2 h
          cases dir
          · exact le_trans (α := ℝ) hlu.1 hb
          · exact le_trans (α := ℝ) hb hlu.2
  · cases h

/-- A backward sweep whose rule is sound in both directions at every node bounds the objective
`obj · v out` at the point between the values of its lower and upper affine forms at the input's
coordinates. -/
theorem sweep_encloses {G : IR.Graph} {P : IR.Payload α}
    {ibp : Array (Option (FlatBox α))} {ctx : AffineContext} {dims : Nat → Nat}
    {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v)
    {rule : State α → Nat → FlatBox α → IR.Operator → List IR.Ref →
      State α}
    (hrule : ∀ dir k, k < G.nodes.size → RuleSound dir G rule dims v ctx.inputId k)
    {out : Nat} {obj : FlatTensor α} (hobj : obj.shape = dims out)
    {lower upper : Linear α ctx.inputDim 1}
    (h : sweep (sweepStep rule G P ibp ctx) G ctx ibp out obj = some (lower, upper)) :
    affineValue lower (fun i => v ctx.inputId i.val) ≤ objectiveValue dims v out obj ∧
      objectiveValue dims v out obj ≤ affineValue upper (fun i => v ctx.inputId i.val) :=
  ⟨sweep_bound .lower hG (hrule .lower) hobj h, sweep_bound .upper hG (hrule .upper) hobj h⟩

/-! ## The shared rules -/

/-- The real semantics of operator node `id` that the shared backward rules rely on: the node's
coordinates `v id` are the real operator applied to the coordinates of its arguments.

* `detach`, `reshape`: `v id = v r` (`CopyEquation`).
* `add`, `sub`: `v id = v r₁ + v r₂` and `v id = v r₁ - v r₂` entrywise (`BinaryEquation`).
* `linear`: `v id = W x + b` on each of the `L.size` leading rows of the input `x`, for the
  constant weight `W` and bias `b` (`LinearEquation`).
* `reduce .sum`, `slice`, `permute` with input shape `s`: `v id` is `Tensor.reduce .sum`,
  `Tensor.slice` or `Tensor.permute` applied to the input tensor.
* `cat`: when there is one reference per block size, block `j` of `catLayout` is `v` of the
  `j`-th reference.
* `conv`: with constant kernel `K` and bias `b`, the node and its input have the widths of the
  output and input shapes, and `v id` is the forward rule of `Op.conv` at `ℝ` applied to the real
  values of `K`, `b` and the input tensor.

Every other operator, including the reductions other than `sum`, is unconstrained (`True`).

Indexing. A node's coordinates are its entries in row-major order. "The input tensor" of shape `s`
means any `x : Tensor ℝ s` with `x c = v r (Coord.linearize c)`, and those clauses also require
`dims r = s.size`. Constants are read with `constAt?`, so the `linear` and `conv` clauses hold for
the constants the lookup returns and say nothing when it fails. -/
def Equation (G : IR.Graph) (P : IR.Payload α) (dims : Nat → Nat) (v : Nat → Nat → ℝ)
    (id : Nat) : IR.Operator → List IR.Ref → Prop
  | ⟨_, _, .detach⟩, [r] => CopyEquation dims v id r.node
  | ⟨_, _, .reshape _⟩, [r] => CopyEquation dims v id r.node
  | ⟨_, _, .add⟩, [r₁, r₂] => BinaryEquation dims v id r₁.node r₂.node (· + ·)
  | ⟨_, _, .sub⟩, [r₁, r₂] => BinaryEquation dims v id r₁.node r₂.node (· - ·)
  | ⟨_, _, .linear (lead := L) (inDim := n) (outDim := m)⟩, [rW, rb, rx] =>
      ∀ W b, constAt? G P rW (.value [m, n]) = some W → constAt? G P rb (.value [m]) = some b →
        LinearEquation dims v id rx.node L.size W b
  | ⟨_, _, .reduce (s := s) .sum axes keepdim _⟩, [r] =>
      dims r.node = s.size ∧ ∀ x : Tensor ℝ s, (∀ c, x c = v r.node (Coord.linearize c).val) →
        ∀ c, v id (Coord.linearize c).val = (Tensor.reduce .sum x axes keepdim) c
  | ⟨_, _, .slice (s := s) axes starts stops steps hv⟩, [r] =>
      dims r.node = s.size ∧ ∀ x : Tensor ℝ s, (∀ c, x c = v r.node (Coord.linearize c).val) →
        ∀ c, v id (Coord.linearize c).val = (Tensor.slice x axes starts stops steps hv) c
  | ⟨_, _, .cat (s := s) dim sizes⟩, refs =>
      refs.length = sizes.length →
        ∀ (j : Fin (catLayout s dim.val sizes).lengths.length)
          (i : Fin ((catLayout s dim.val sizes).parentShape j).size),
          v id ((catLayout s dim.val sizes).flatEquiv ⟨j, i⟩).val =
            v (refs.map (·.node)).toArray[j.val]! i.val
  | ⟨_, _, .permute (s := s) σ out hout⟩, [r] =>
      dims r.node = s.size ∧ ∀ x : Tensor ℝ s, (∀ c, x c = v r.node (Coord.linearize c).val) →
        ∀ c, v id (Coord.linearize c).val = Tensor.permute x σ out hout c
  | ⟨_, _, .conv (k := k) cd stride padLow padHigh dilation groups (x := xs) (y := ys) hlead hx
      hy valid⟩, [rK, rb, rx] =>
      ∀ K b, constAt? G P rK (.value k) = some K →
        constAt? G P rb (.value [k.extent (cd.kernel ⟨0, by omega⟩)]) = some b →
          dims rx.node = xs.size ∧ dims id = ys.size ∧
            ∀ rule, (Op.conv cd stride padLow padHigh dilation groups hlead hx hy valid).rule?
                (α := ℝ) = some rule →
              ∀ x : Tensor ℝ xs, (∀ c, x c = v rx.node (Coord.linearize c).val) →
                ∀ c, v id (Coord.linearize c).val =
                  (rule.forward (Tensor.map value K, Tensor.map value b, x, ())).1 c
  | _, _ => True

/-- Every node below `k` is pending. -/
theorem mem_pending_of_lt {input k p : Nat} (h : p < k) : p ∈ pending input k := by
  simp [pending, h]

/-- The box of a reference encloses its node's coordinates. -/
theorem box?_encloses {G : IR.Graph} {P : IR.Payload α}
    {ibp : Array (Option (FlatBox α))} {ctx : AffineContext} {dims : Nat → Nat}
    {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v) {r : IR.Ref} {B : FlatBox α}
    (h : box? ibp r = some B) : RowEncloses B (dims r.node) (v r.node) := by
  unfold box? at h
  split at h
  · exact hG.ibp_encloses _ _ h
  · cases h

/-- A copy passes the coefficient to its reference. -/
theorem copy_sound {dims : Nat → Nat} {v : Nat → Nat → ℝ} {input k : Nat}
    {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) {p : Nat} (hp : p < k) (heq : CopyEquation dims v k p)
    {aY : FlatBox α} {a : Nat → ℝ} (ha : RowEncloses aY (dims k) a) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims k) a (v k))
      (State.addCoefficient st p aY) :=
  Or.inr ⟨State.addCoefficient_size .., represents_copy h (by omega) (mem_pending_of_lt hp) ha heq⟩

/-- A sum passes the coefficient to both references. -/
theorem add_sound {dims : Nat → Nat} {v : Nat → Nat → ℝ} {input k : Nat}
    {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) {p q : Nat} (hp : p < k) (hq : q < k)
    (heq : BinaryEquation dims v k p q (· + ·))
    {aY : FlatBox α} {a : Nat → ℝ} (ha : RowEncloses aY (dims k) a) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims k) a (v k))
      (State.addCoefficient (State.addCoefficient st p aY) q aY) :=
  Or.inr ⟨by simp, represents_addParents h (by omega) (by omega) (mem_pending_of_lt hp)
    (mem_pending_of_lt hq) ha heq.1 heq.2.1 heq.2.2⟩

/-- A difference passes the coefficient to its first reference and its negation to the second. -/
theorem sub_sound {dims : Nat → Nat} {v : Nat → Nat → ℝ} {input k : Nat}
    {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) {p q : Nat} (hp : p < k) (hq : q < k)
    (heq : BinaryEquation dims v k p q (· - ·))
    {aY : FlatBox α} {a : Nat → ℝ} (ha : RowEncloses aY (dims k) a) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims k) a (v k))
      (State.addCoefficient (State.addCoefficient st p aY) q (FlatBox.neg aY)) :=
  Or.inr ⟨by simp, represents_subParents h (by omega) (by omega) (mem_pending_of_lt hp)
    (mem_pending_of_lt hq) ha heq.1 heq.2.1 heq.2.2⟩

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.Op
open Conv Tensor
open Graph
open CROWN.Directed
section Lawful
open Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A linear layer with constant weight and bias at `rows` rows passes the transposed coefficient
to its input and the bias term to the constant. -/
theorem linear_sound {dims : Nat → Nat} {v : Nat → Nat → ℝ} {input k : Nat}
    {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) {p : Nat} (hp : p < k) {rows m n : Nat}
    {W : Tensor α [m, n]} {b : Tensor α [m]} (heq : LinearEquation dims v k p rows W b)
    {aY : FlatBox α} {a : Nat → ℝ} (ha : RowEncloses aY (dims k) a) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims k) a (v k))
      (match Directed.linearBackward? rows aY W b with
        | some (aX, c) => addConstant (State.addCoefficient st p aX) c.lo c.hi
        | none => st.fail) := by
  split
  · next aX c hres =>
    obtain ⟨hdk, hdp, hy⟩ := heq
    obtain ⟨hr, -, hs⟩ := represents_linear h p (by omega) (mem_pending_of_lt hp) hdp
      (hdk ▸ ha) W b hy hres
    exact Or.inr ⟨hs, by simpa only [hdk] using hr⟩
  · exact Or.inl rfl

/-- The pullback `sliceBackward?` of a box that encloses `A` encloses `Tensor.sliceBackward` of `A`,
which is zero at the entries the slice does not read. -/
theorem sliceBackward?_encloses {s : Shape} {axes : List (Fin s.rank)}
    {starts stops steps : List Nat} {aY aX : FlatBox α}
    {A : Tensor ℝ (s.slice axes starts stops steps)}
    (hA : Op.Directed.Encloses aY (flatOfSome ⟨_, A⟩))
    (hX : sliceBackward? axes starts stops steps aY = some aX) :
    Op.Directed.Encloses aX (flatOfSome ⟨s, Tensor.sliceBackward axes starts stops steps A⟩) := by
  unfold sliceBackward? at hX
  split at hX
  · rename_i hw
    obtain rfl := Option.some.inj hX
    refine Op.Directed.encloses_of_coord rfl fun c => ?_
    dsimp only
    rw [Tensor.getAtOrZero_reshape_linearize, Tensor.getAtOrZero_reshape_linearize]
    simp only [Tensor.sliceBackward, Tensor.get_ofCoordFn]
    split_ifs
    · exact Op.Directed.encloses_reshape hA hw _
    · simp only [LawfulBoundOps.toReal_zero, le_refl, and_self]
  · cases hX

/-- A slice along any axes with any steps passes the coefficient, written back by
`Tensor.sliceBackward` with zeros at the entries the slice does not read, to its reference. -/
theorem slice_sound {dims : Nat → Nat} {v : Nat → Nat → ℝ} {input k : Nat} {st : State α}
    {z : ℝ} (h : Represents dims v input k st z) (hk : k < st.coeffs.size) {p : Nat} (hp : p < k)
    {s : Shape} {axes : List (Fin s.rank)} {starts stops steps : List Nat}
    {hv : Shape.SliceValid s axes starts stops steps} (hdim : dims p = s.size)
    (hy : ∀ x : Tensor ℝ s, (∀ c, x c = v p (Coord.linearize c).val) →
      ∀ c, v k (Coord.linearize c).val = (Tensor.slice x axes starts stops steps hv) c)
    {aY aX : FlatBox α} {a : Nat → ℝ} (ha : RowEncloses aY (dims k) a)
    (hX : sliceBackward? axes starts stops steps aY = some aX) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims k) a (v k))
      (State.addCoefficient st p aX) := by
  have hw : aY.dim = (s.slice axes starts stops steps).size := by
    unfold sliceBackward? at hX
    split at hX
    · assumption
    · cases hX
  have hd : dims k = (s.slice axes starts stops steps).size := ha.1.symm.trans hw
  obtain ⟨A, hA⟩ : ∃ A : Tensor ℝ (s.slice axes starts stops steps),
      ∀ c, A c = a (Coord.linearize c).val :=
    ⟨Tensor.ofCoordFn _, Tensor.get_ofCoordFn _⟩
  obtain ⟨x, hx⟩ : ∃ x : Tensor ℝ s, ∀ c, x c = v p (Coord.linearize c).val :=
    ⟨Tensor.ofCoordFn _, Tensor.get_ofCoordFn _⟩
  have hB := sliceBackward?_encloses (Op.Directed.encloses_of_coord hw fun c => by
    rw [hA]; exact ha.2 ⟨_, hd ▸ (Coord.linearize c).isLt⟩) hX
  have hB' : RowEncloses aX (dims p) fun j => getAtOrZero (flatOfSome
      ⟨s, Tensor.sliceBackward axes starts stops steps A⟩).tensor [j] := by
    rw [hdim]; exact hB
  refine Or.inr ⟨State.addCoefficient_size .., ?_⟩
  convert represents_add h p (by omega) (mem_pending_of_lt hp) aX _ hB' using 2
  rw [hd, hdim, dot_eq_sum_coord, dot_eq_sum_coord]
  simp only [← hA, hy x hx, ← hx, flatOfSome, Tensor.getAtOrZero_reshape_linearize]
  simpa only [Tensor.inner_eq_sum, mul_comm] using Tensor.inner_slice hv x A

/-- A permutation of the axes passes the coefficient, permuted back by `Shape.unpermute`, to its
reference. -/
theorem permute_sound {dims : Nat → Nat} {v : Nat → Nat → ℝ}
    {input k : Nat} {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) {p : Nat} (hp : p < k) {s out : Shape}
    {σ : Equiv.Perm (Fin s.rank)} (hout : out = s.permute σ) (hdim : dims p = s.size)
    (hy : ∀ x : Tensor ℝ s, (∀ c, x c = v p (Coord.linearize c).val) →
      ∀ c, v k (Coord.linearize c).val = Tensor.permute x σ out hout c)
    {aY aX : FlatBox α} {a : Nat → ℝ} (ha : RowEncloses aY (dims k) a)
    (hX : Op.permuteBox? (s.unpermute σ hout) s (s.permute_unpermute σ hout).symm aY = some aX) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims k) a (v k))
      (State.addCoefficient st p aX) := by
  have hw : aY.dim = out.size := by
    unfold Op.permuteBox? at hX
    split at hX
    · assumption
    · cases hX
  have hd : dims k = out.size := ha.1.symm.trans hw
  obtain ⟨A, hA⟩ : ∃ A : Tensor ℝ out, ∀ c, A c = a (Coord.linearize c).val :=
    ⟨Tensor.ofCoordFn _, Tensor.get_ofCoordFn _⟩
  obtain ⟨x, hx⟩ : ∃ x : Tensor ℝ s, ∀ c, x c = v p (Coord.linearize c).val :=
    ⟨Tensor.ofCoordFn _, Tensor.get_ofCoordFn _⟩
  have hB := Op.Directed.permuteBox?_encloses (Op.Directed.encloses_of_coord hw fun c => by
    rw [hA]; exact ha.2 ⟨_, hd ▸ (Coord.linearize c).isLt⟩) hX
  have hB' : RowEncloses aX (dims p) fun j => getAtOrZero (flatOfSome
      ⟨s, Tensor.permute A (s.unpermute σ hout) s (s.permute_unpermute σ hout).symm⟩).tensor [j] :=
          by
    rw [hdim]; exact hB
  refine Or.inr ⟨State.addCoefficient_size .., ?_⟩
  convert represents_add h p (by omega) (mem_pending_of_lt hp) aX _ hB' using 2
  rw [hd, hdim, dot_eq_sum_coord, dot_eq_sum_coord]
  simp only [← hA, hy x hx, ← hx, flatOfSome, Tensor.getAtOrZero_reshape_linearize]
  simpa only [Tensor.dotProduct, mul_comm] using Tensor.dot_permute_left x σ hout A

/-- A sum over any axes passes the coefficient, broadcast back along `Shape.reduceAxes`, to its
reference. -/
theorem sum_sound [Op.Capabilities α] {dims : Nat → Nat} {v : Nat → Nat → ℝ}
    {input k : Nat} {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) {p : Nat} (hp : p < k) {s : Shape} {axes : List (Fin s.rank)}
    {keepdim : Bool} (hdim : dims p = s.size)
    (hy : ∀ x : Tensor ℝ s, (∀ c, x c = v p (Coord.linearize c).val) →
      ∀ c, v k (Coord.linearize c).val = (Tensor.reduce .sum x axes keepdim) c)
    {aY aX : FlatBox α} {a : Nat → ℝ} (ha : RowEncloses aY (dims k) a)
    (hX : sumBackward? axes keepdim aY = some aX) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims k) a (v k))
      (State.addCoefficient st p aX) := by
  have hw : aY.dim = (s.reduce axes keepdim).size := by
    unfold sumBackward? endpointsBox? at hX
    split at hX
    · assumption
    · cases hX
  have hd : dims k = (s.reduce axes keepdim).size := ha.1.symm.trans hw
  obtain ⟨A, hA⟩ : ∃ A : Tensor ℝ (s.reduce axes keepdim), ∀ c, A c = a (Coord.linearize c).val :=
    ⟨Tensor.ofCoordFn _, Tensor.get_ofCoordFn _⟩
  obtain ⟨x, hx⟩ : ∃ x : Tensor ℝ s, ∀ c, x c = v p (Coord.linearize c).val :=
    ⟨Tensor.ofCoordFn _, Tensor.get_ofCoordFn _⟩
  have hB := Op.Directed.endpointsBox?_encloses (hop := .broadcast _ _) rfl
    (F := fun y => Tensor.broadcast y s _ (s.reduce_broadcastDims axes keepdim))
    (fun y c => by simp only [Tensor.broadcast_apply, Tensor.map_apply])
    (fun y y' hyy c => by simp only [Tensor.broadcast_apply]; exact hyy _)
    (Op.Directed.encloses_of_coord hw fun c => by
      rw [hA]; exact ha.2 ⟨_, hd ▸ (Coord.linearize c).isLt⟩) hX
  have hB' : RowEncloses aX (dims p) fun j => getAtOrZero (flatOfSome
      ⟨s, Tensor.broadcast A s _ (s.reduce_broadcastDims axes keepdim)⟩).tensor [j] := by
    rw [hdim]; exact hB
  refine Or.inr ⟨State.addCoefficient_size .., ?_⟩
  convert represents_add h p (by omega) (mem_pending_of_lt hp) aX _ hB' using 2
  rw [hd, hdim, dot_eq_sum_coord, dot_eq_sum_coord]
  simp only [← hA, hy x hx, ← hx, flatOfSome, Tensor.getAtOrZero_reshape_linearize]
  simpa only [Tensor.dotProduct, mul_comm] using Tensor.dot_reduce_sum x axes keepdim A

/-! ## The transposed convolution -/

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.PartialCoefficients
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The lower end of entry `i` of a partial table, zero where it has none. -/
def lower {n : Nat} (cx : PartialCoefficients α n) (i : Fin n) : α :=
  ((cx.getScalar i).map (·.lo)).getD 0

/-- The upper end of entry `i` of a partial table, zero where it has none. -/
def upper {n : Nat} (cx : PartialCoefficients α n) (i : Fin n) : α :=
  ((cx.getScalar i).map (·.hi)).getD 0

/-- A partial table encloses the real coefficients `f`: each entry's interval holds its
coefficient, and an absent entry stands for zero. -/
def Encloses {n : Nat} (cx : PartialCoefficients α n) (f : Nat → ℝ) : Prop :=
  ∀ i : Fin n, value (PartialCoefficients.lower cx i) ≤ f i ∧ f i ≤
      value (PartialCoefficients.upper cx i)

/-- A table of `n` absent entries encloses the zero coefficients. -/
theorem encloses_full (n : Nat) :
    PartialCoefficients.Encloses (Tensor.full [n] (none : Option (Interval α)))
        (fun _ => 0) := fun i => by
  simp [PartialCoefficients.lower, PartialCoefficients.upper, LawfulBoundOps.toReal_zero]

end TorchLean.CROWN.PartialCoefficients

namespace TorchLean.CROWN.PartialCoefficients.Encloses
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- An absent entry of a partial table that encloses `f` stands for the coefficient zero. -/
theorem eq_zero {n : Nat} {cx : PartialCoefficients α n} {f : Nat → ℝ}
    (h : PartialCoefficients.Encloses cx f) {i : Fin n} (hi : cx.getScalar i = none) : f i = 0 := by
  have hfi := h i
  simp only [PartialCoefficients.lower, PartialCoefficients.upper, hi,
      Option.map_none, Option.getD_none,
    LawfulBoundOps.toReal_zero] at hfi
  exact le_antisymm hfi.2 hfi.1

end TorchLean.CROWN.PartialCoefficients.Encloses

namespace TorchLean.CROWN.Directed
open TorchLean.CROWN.Op
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- Adding `d` to coefficient `i < n` adds `d` times entry `i` to the pairing. -/
theorem dot_update_add {n : Nat} {f x : Nat → ℝ} {i : Nat} (hi : i < n) (d : ℝ) :
    Directed.dot n (Function.update f i (f i + d)) x = Directed.dot n f x + d * x i := by
  simp only [Directed.dot, dotProduct, Function.comp_apply]
  have : ∀ j : Fin n, Function.update f i (f i + d) j.val * x j.val =
      f j.val * x j.val + if j = ⟨i, hi⟩ then d * x i else 0 := by
    intro j
    by_cases h : j.val = i
    · have : j = ⟨i, hi⟩ := Fin.ext h
      subst this; simp; ring
    · have : j ≠ ⟨i, hi⟩ := fun e => h (congrArg Fin.val e)
      simp [h, this]
  rw [Finset.sum_congr rfl (fun j _ => this j), Finset.sum_add_distrib]
  simp

end TorchLean.CROWN.Directed

namespace TorchLean.CROWN.Op
open Conv Tensor
open Graph
open CROWN.Directed
section Lawful
open Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.PartialCoefficients
open TorchLean.CROWN.Op
open TorchLean.Tensor
open TorchLean.CROWN.Directed
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- If `cx` encloses `f`, accumulating an interval that holds `d` at entry `i` encloses `f` with
`d` added to entry `i`. -/
theorem add_encloses {n : Nat} {cx : PartialCoefficients α n} {f : Nat → ℝ}
    (h : PartialCoefficients.Encloses cx f) (i : Fin n) {w : Interval α} {d : ℝ}
    (hd : LawfulBoundOps.Contains w d) :
    PartialCoefficients.Encloses (PartialCoefficients.add cx i w)
        (Function.update f i (f i + d)) := by
  intro j
  by_cases hji : j = i
  · subst hji
    have hfi := h j
    have hself : (PartialCoefficients.add cx j w).getScalar j = some (match cx.getScalar j with
        | some w0 => ⟨BoundOps.addDown w0.lo w.lo, BoundOps.addUp w0.hi w.hi⟩
        | none => w) := by
      simp only [PartialCoefficients.add, Tensor.getScalar_eq_apply, Tensor.get_modify_self]
      cases cx (j, ()) <;> rfl
    rw [PartialCoefficients.lower, PartialCoefficients.upper, hself]
    split
    · next w0 hw0 =>
      simp only [PartialCoefficients.lower, PartialCoefficients.upper, hw0, Option.map_some,
          Option.getD_some] at hfi
      simp only [Option.map_some, Option.getD_some, Function.update_self]
      constructor
      · linarith [LawfulBoundOps.addDown_le w0.lo w.lo, hd.1]
      · linarith [LawfulBoundOps.le_addUp w0.hi w.hi, hd.2]
    · next hw0 =>
      simp only [Option.map_some, Option.getD_some, Function.update_self, h.eq_zero hw0,
        zero_add]
      exact hd
  · have hj' : (j : Nat) ≠ i := fun e => hji (Fin.ext e)
    have hset : (PartialCoefficients.add cx i w).getScalar j = cx.getScalar j := by
      simp only [PartialCoefficients.add, Tensor.modify, Tensor.getScalar_eq_apply]
      exact Tensor.get_set_ne _ _ fun e => hji (congrArg Prod.fst e).symm
    simp only [PartialCoefficients.lower, PartialCoefficients.upper, hset,
        Function.update_of_ne hj']
    exact h j

/-- A partial table's box encloses its coefficients. -/
theorem toBox?_encloses {n : Nat} {cx : PartialCoefficients α n} {f : Nat → ℝ}
    (h : PartialCoefficients.Encloses cx f) {B : FlatBox α}
    (hB : PartialCoefficients.toBox? cx = some B) :
    RowEncloses B n f := by
  unfold PartialCoefficients.toBox? at hB
  split at hB
  · cases hB
    refine ⟨rfl, fun i => ?_⟩
    simp only [Tensor.getAtOrZero_eq_getScalar, Tensor.getScalar_ofFn]
    exact h i
  · cases hB

/-- A table without entries stands for zero coefficients. -/
theorem dot_eq_zero_of_toBox?_eq_none {n : Nat} {cx : PartialCoefficients α n} {f : Nat → ℝ}
    (h : PartialCoefficients.Encloses cx f)
    (hB : PartialCoefficients.toBox? cx = none) (x : Nat → ℝ) :
    Directed.dot n f x = 0 := by
  unfold PartialCoefficients.toBox? at hB
  split at hB
  · cases hB
  · next hany =>
    simp only [Bool.not_eq_true, List.any_eq_false, List.mem_finRange, true_implies] at hany
    simp only [Directed.dot, dotProduct, Function.comp_apply]
    refine Finset.sum_eq_zero fun i _ => ?_
    have hnone : cx.getScalar i = none := by
      have := hany i
      cases hc : cx.getScalar i with
      | none => rfl
      | some w => simp [hc] at this
    rw [h.eq_zero hnone, zero_mul]

end TorchLean.CROWN.PartialCoefficients

namespace TorchLean.CROWN.Op
open Conv Tensor
open Graph
open CROWN.Directed
section Lawful
open Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The row-major Horner fold over the extents and the indices of a coordinate takes the
accumulator `acc` to `acc` times the number of entries plus the coordinate's flat index. -/
theorem foldl_zip_toList : (l : List Nat) → (c : Shape.Coord l) → (acc : Nat) →
    (l.zip (Shape.Coord.toList _ c)).foldl (fun acc x => match x with | (e, i) => acc * e + i)
        acc = acc * Shape.size l + (Coord.linearize c).val
  | [], c, acc => by
      have h : (Coord.linearize c).val = 0 := by
        have := (Coord.linearize c).isLt
        simp only [Shape.size_nil] at this
        omega
      simp [Shape.Coord.toList, h]
  | n :: l, (i, c), acc => by
      simp only [Shape.Coord.toList, List.zip_cons_cons, List.foldl_cons]
      rw [foldl_zip_toList l c]
      have h := Coord.linearize_cons_val (n := n) (s := l) i c
      rw [h]
      simp only [Shape.size_cons]
      ring

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.Shape
open TorchLean.CROWN
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The product fold of a list from `acc` is `acc` times the number of entries of its shape. -/
theorem foldl_mul_eq_size : (l : List Nat) → (acc : Nat) →
    l.foldl (fun x y => x * y) acc = acc * Shape.size l
  | [], acc => by simp
  | n :: l, acc => by
      rw [List.foldl_cons, foldl_mul_eq_size l]
      simp only [Shape.size_cons]
      ring

end TorchLean.Shape

namespace TorchLean.CROWN.Op
open Conv Tensor
open Graph
open CROWN.Directed
section Lawful
open Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- Reading the entries of a vector of naturals along an equality of lengths lists its data. -/
theorem map_finRange_getScalar {m d : Nat} (e : m = d) (t : Tensor Nat [d]) :
    (List.finRange m).map (fun j => t.getScalar (Fin.cast e j)) = t.toArray.toList := by
  subst e
  refine List.ext_getElem (by simp) fun i h₁ h₂ => ?_
  rw [Tensor.getElem_toArray_toList t ⟨i, by simpa using h₁⟩]
  simp

/-- The `getD` of a vector's data at an index of the vector is its entry there. -/
theorem getD_data_toList {m d : Nat} (e : m = d) (t : Tensor Nat [d]) (j : Fin m) :
    t.toArray.toList.getD j.val 0 = t.getScalar (Fin.cast e j) := by
  subst e
  rw [List.getD_eq_getElem _ _ (by simp), Tensor.getElem_toArray_toList t j]
  rfl

/-- The output extents `channelsFirstConvBackward?` computes per spatial axis are those of
`outSpatialDilated`. -/
theorem map_finRange_slidingWindow {m d : Nat} (e : m = d)
    (T KT sT dT lT hT : Tensor Nat [d]) :
    (List.finRange m).map (fun j => Shape.windowCount (T.toArray.toList.getD j.val 0)
        (KT.toArray.toList.getD j.val 0) (sT.getScalar (Fin.cast e j)) (dT.getScalar (Fin.cast e j))
        (lT.getScalar (Fin.cast e j)) (hT.getScalar (Fin.cast e j))) =
      (outSpatialDilated T KT sT dT lT hT).toArray.toList := by
  rw [← map_finRange_getScalar e (outSpatialDilated T KT sT dT lT hT)]
  congr 1
  funext j
  simp only [outSpatialDilated, Shape.Window.convOutputSpatial, Tensor.getScalar_ofFn,
    getD_data_toList e]

/-- A left fold adding `f i` over `List.range m` adds the sum of `f` below `m`. -/
theorem foldl_range_add (f : Nat → ℝ) : (m : Nat) → (R : ℝ) →
    (List.range m).foldl (fun R i => R + f i) R = R + ∑ i ∈ Finset.range m, f i
  | 0, R => by simp
  | m + 1, R => by
      rw [List.range_succ, List.foldl_append, foldl_range_add f m R, Finset.sum_range_succ]
      simp only [List.foldl_cons, List.foldl_nil]
      ring

/-- A sum over the flat entries of `(L, O, l...)` is the sum over the leading index, the channel and
the coordinates of `l`, at the row-major flat index `(n * O + oc) * size + c`. -/
theorem sum_range_channels (f : Nat → ℝ) (L O : Nat) (l : List Nat) :
    ∑ i ∈ Finset.range (L * (O * Shape.size l)), f i =
      ∑ n ∈ Finset.range L, ∑ oc ∈ Finset.range O, ∑ c : Shape.Coord l,
        f ((n * O + oc) * Shape.size l + (Coord.linearize c).val) := by
  rw [TorchLean.Finset.sum_range_mul]
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [TorchLean.Finset.sum_range_mul]
  refine Finset.sum_congr rfl fun oc _ => ?_
  rw [Finset.sum_range]
  refine (Fintype.sum_bijective (fun c => Coord.linearize c)
    (Function.bijective_iff_has_inverse.mpr ⟨Coord.unlinearize,
      Coord.unlinearize_linearize, Coord.linearize_unlinearize⟩) _ _ fun c => ?_).symm
  congr 1
  ring



/-- A relation that each step keeps holds between a fold over `List.range m` and a fold over
`List.finRange m` that read the same indices. -/
theorem foldl_range_rel {β γ : Type} (rel : β → γ → Prop) (m : Nat) {left : β → Nat → β}
    {right : γ → Fin m → γ} {b : β} {c : γ} (h : rel b c)
    (step : ∀ (i : Fin m) b c, rel b c → rel (left b i.val) (right c i)) :
    rel ((List.range m).foldl left b) ((List.finRange m).foldl right c) := by
  rw [← List.map_coe_finRange_eq_range, List.foldl_map]
  exact List.foldl_rel h fun i _ b c hbc => step i b c hbc

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.Conv
open TorchLean.CROWN
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A relation that each step keeps at the index lists of the coordinates holds between two index
folds over the same extents. -/
theorem foldlIndices_rel_coord {β γ : Type} (rel : β → γ → Prop) (dims : List Nat)
    {left : β → List Nat → β} {right : γ → List Nat → γ} {b : β} {c : γ} (h : rel b c)
    (step : ∀ (k : Shape.Coord dims) b c, rel b c →
      rel (left b (Shape.Coord.toList _ k)) (right c (Shape.Coord.toList _ k))) :
    rel (Conv.foldlIndices dims b left)
      (Conv.foldlIndices dims c right) := by
  rw [Conv.foldlIndices_eq_foldl, Conv.foldlIndices_eq_foldl]
  refine Tensor.foldl_rel _ _ _ _ rel _ _ h fun k b c hbc => ?_
  simpa only [Tensor.coordinates, Tensor.get_ofCoordFn,
    id] using step k b c hbc

end TorchLean.Conv

namespace TorchLean.CROWN.Op
open Conv Tensor
open Graph
open CROWN.Directed
section Lawful
open Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- An index list of the shape's length whose entries are below the extents is the index list of
a coordinate. -/
theorem exists_toList : (l : List Nat) → (idx : List Nat) → idx.length = l.length →
    (idx.zip l).all (fun x => decide (x.1 < x.2)) = true →
    ∃ c : Shape.Coord l, Shape.Coord.toList _ c = idx
  | [], [], _, _ => ⟨PUnit.unit, rfl⟩
  | n :: l, i :: idx, hlen, hall => by
      simp only [List.zip_cons_cons, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hall
      obtain ⟨c, hc⟩ := exists_toList l idx (by simpa using hlen) hall.2
      exact ⟨(⟨i, hall.1⟩, c), by simp [Shape.Coord.toList, hc]⟩

/-- The index list of a coordinate has its entries below the extents. -/
theorem all_toList : (l : List Nat) → (c : Shape.Coord l) →
    ((Shape.Coord.toList _ c).zip l).all (fun x => decide (x.1 < x.2)) = true
  | [], _ => rfl
  | n :: l, (i, c) => by
      simp only [Shape.Coord.toList, List.zip_cons_cons, List.all_cons, Bool.and_eq_true,
        decide_eq_true_eq]
      exact ⟨i.isLt, all_toList l c⟩

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.Tensor
open TorchLean.CROWN TorchLean.CROWN.Op
open TorchLean.Tensor
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A total read at an index list with an entry out of range is zero. -/
theorem getAtOrZero_eq_zero_of_not_all {l : List Nat} (t : Tensor ℝ l)
    {idx : List Nat}
    (h : ¬ (idx.zip l).all (fun x => decide (x.1 < x.2)) = true) :
    getAtOrZero t idx = 0 := by
  rw [Tensor.getAtOrZero_eq_sum_indicator]
  refine Finset.sum_eq_zero fun c _ => ite_eq_right fun hc => h ?_
  rw [hc]
  exact all_toList l c

end TorchLean.Tensor

namespace TorchLean.Conv
open TorchLean.CROWN
open TorchLean.Conv TorchLean.Tensor
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A dilated input index has one entry per output index. -/
theorem length_dilatedInputIndex? :
    {outIdx kIdx stride dilation pads inIdx : List Nat} →
    Conv.dilatedInputIndex? outIdx kIdx stride dilation pads = some inIdx →
      inIdx.length = outIdx.length
  | [], [], [], [], [], inIdx, h => by
      simp only [Conv.dilatedInputIndex?, Option.some.injEq] at h
      simp [← h]
  | o :: os, k :: ks, s :: ss, d :: ds, p :: ps, inIdx, h => by
      simp only [Conv.dilatedInputIndex?] at h
      split at h
      · cases h
      · split at h
        · cases h
        · next rest hrest =>
          simp only [Option.some.injEq] at h
          subst h
          simp [length_dilatedInputIndex? hrest]
  | [], [], [], [], _ :: _, _, h | [], [], [], _ :: _, _, _, h | [], [], _ :: _, _, _, _, h
  | [], _ :: _, _, _, _, _, h | _ :: _, [], _, _, _, _, h | _ :: _, _ :: _, [], _, _, _, h
  | _ :: _, _ :: _, _ :: _, [], _, _, h | _ :: _, _ :: _, _ :: _, _ :: _, [], _, h => by
      simp [Conv.dilatedInputIndex?] at h

end TorchLean.Conv

namespace TorchLean.CROWN.Op
open Conv Tensor
open Graph
open CROWN.Directed
section Lawful
open Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.PartialCoefficients
open TorchLean.CROWN.Op
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A tap that reads the input at entry `j` adds `ao` times the weight `w` there: the pairing gains
`ao` times the input read times the weight. -/
theorem add_tap {N : Nat} {xf g g₁ : Nat → ℝ} {ao acc read kread : ℝ}
    {cx : PartialCoefficients α N} {j : Nat} {alo ahi w : α}
    (hpe : PartialCoefficients.Encloses cx g₁)
    (hd : Directed.dot N g₁ xf = Directed.dot N g xf + ao * acc) (hj : j < N)
    (hao : value alo ≤ ao ∧ ao ≤ value ahi) (hread : read = xf j) (hk : kread = value w) :
    ∃ g', PartialCoefficients.Encloses
        (PartialCoefficients.add cx ⟨j, hj⟩ (Interval.mul ⟨alo, ahi⟩ (.point w))) g' ∧
      Directed.dot N g' xf = Directed.dot N g xf + ao * (acc + read * kread) := by
  refine ⟨_, PartialCoefficients.add_encloses hpe ⟨j, hj⟩
    (Interval.mul_encloses hao ⟨le_rfl, le_rfl⟩), ?_⟩
  rw [Directed.dot_update_add hj, hd, hread, hk]
  ring

end TorchLean.CROWN.PartialCoefficients

namespace TorchLean.CROWN.Op
open Conv Tensor
open Graph
open CROWN.Directed
section Lawful
open Shape (Coord)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A tap that reads padding leaves the coefficients and adds nothing. -/
theorem padding_tap {N : Nat} {xf g g₁ : Nat → ℝ} {ao acc read kread : ℝ}
    {cx : PartialCoefficients α N} (hpe : PartialCoefficients.Encloses cx g₁)
    (hd : Directed.dot N g₁ xf = Directed.dot N g xf + ao * acc) (hread : read = 0) :
    ∃ g', PartialCoefficients.Encloses cx g' ∧ Directed.dot N g' xf =
      Directed.dot N g xf + ao * (acc + read * kread) :=
  ⟨g₁, hpe, by rw [hd, hread]; ring⟩

/-- One output entry of the transposed convolution keeps the pairing: when its taps add `ao` times
the gathered sum `core` to the pairing of the coefficients with the inputs, adding the interval of
`ao` times the bias `bv` to the constant adds `ao` times the output `core + bv` to the objective. -/
theorem bias_step {n : Nat} {xf g : Nat → ℝ} {e R ao core vb : ℝ} {cxI : PartialCoefficients α n}
    {c₁ c₂ alo ahi bv : α} (he₁ : value c₁ ≤ e) (he₂ : e ≤ value c₂)
    (hR : Directed.dot n g xf + e = R) (hao : value alo ≤ ao ∧ ao ≤ value ahi) (hbv : value bv = vb)
    (hin : ∃ g', PartialCoefficients.Encloses cxI g' ∧ Directed.dot n g' xf =
      Directed.dot n g xf + ao * core) :
    ∃ g' e', PartialCoefficients.Encloses cxI g' ∧
      value (BoundOps.addDown c₁ (Interval.mul ⟨alo, ahi⟩ (.point bv)).lo) ≤ e' ∧
        e' ≤ value (BoundOps.addUp c₂ (Interval.mul ⟨alo, ahi⟩ (.point bv)).hi) ∧
          Directed.dot n g' xf + e' = R + ao * (core + vb) := by
  subst hbv
  obtain ⟨g', hpe, hd⟩ := hin
  have ht := Interval.mul_encloses (bl := bv) (bu := bv) hao ⟨le_rfl, le_rfl⟩
  refine ⟨g', e + ao * value bv, hpe, (LawfulBoundOps.addDown_le _ _).trans (add_le_add he₁ ht.1),
    (add_le_add he₂ ht.2).trans (LawfulBoundOps.le_addUp _ _), ?_⟩
  rw [hd, ← hR]
  ring


/-- The transposed convolution `channelsFirstConvBackward?` of a coefficient box that encloses `a`
encloses the adjoint of the real convolution in PyTorch's layout: there are a real input
coefficient `a'`, enclosed by the input box it returns (and pairing to zero when it returns none),
and a real constant `d` in the bias interval, such that `a` paired with the operator's rule at `ℝ`
on the reals of the kernel and the bias and on any input `x` is `a'` paired with `x` plus `d`. -/
theorem channelsFirstConvBackward?_sound {s k : Shape} {r : Nat} {dims : Shape.ConvDims s k r}
    {stride padLow padHigh dilation : Fin r → Nat} {groups : Nat} {lead xs ys : Shape}
    {hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size}
    {hx : xs = s.expandAxis (dims.input ⟨0, by omega⟩) lead}
    {hy : ys = (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1).expandAxis
      (dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨0, by omega⟩) lead}
    {valid : dims.Valid stride (fun _ => 1) dilation groups 1} {rule : Op.Rule ℝ _ _}
    (hs : (Op.conv dims stride padLow padHigh dilation groups hlead hx hy valid).rule? (α := ℝ) =
      some rule)
    {K : Tensor α k} {b : Tensor α [k.extent (dims.kernel ⟨0, by omega⟩)]} {X aY : FlatBox α}
    {aX : Option (FlatBox α)} {c : Interval α}
    (hback : channelsFirstConvBackward? dims stride padLow padHigh dilation groups K b X aY =
      some (aX, c))
    (hX : X.dim = xs.size) {a : Nat → ℝ} (ha : RowEncloses aY ys.size a) (x : Tensor ℝ xs) :
    ∃ (a' : Nat → ℝ) (d : ℝ), (∀ B, aX = some B → RowEncloses B xs.size a') ∧
      (aX = none → ∀ y, Directed.dot xs.size a' y = 0) ∧ value c.lo ≤ d ∧ d ≤ value c.hi ∧
      ∑ o : ys.Coord, a (Coord.linearize o).val *
          (rule.forward (Tensor.map value K, Tensor.map value b, x, ())).1 o =
        ∑ j : xs.Coord, a' (Coord.linearize j).val * x j + d := by
  unfold channelsFirstConvBackward? at hback
  split at hback
  · rename_i N C sp O I ks dims K b
    extract_lets outSp size at hback
    split at hback
    · next hcond =>
      obtain ⟨hcf, hI, hks, hsp, hg, hXd, hYd⟩ := hcond
      split at hback
      next cx c' hfold =>
      rename_i flat strides dilations pads init _
      simp only [Option.some.injEq, Prod.mk.injEq] at hback
      obtain ⟨rfl, rfl⟩ := hback
      subst hI
      -- State the spatial shape, kernel shape, strides, paddings and dilations as tensors of
      -- length `d`, the form `Conv.forward` takes.
      obtain ⟨d, T, hT⟩ : ∃ d, ∃ T : Tensor Nat [d], T.toArray.toList = sp :=
        ⟨_, Tensor.ofList sp, by simp⟩
      subst hT hsp
      obtain ⟨KT, hKT⟩ : ∃ KT : Tensor Nat [d], KT.toArray.toList = ks :=
        ⟨Tensor.castShape (Tensor.ofList ks) (by simpa using hks), by simp⟩
      subst hKT
      have hlen : KT.toArray.toList.length = T.toArray.toList.length := by simp
      obtain rfl := channelsFirst_eq hlen hcf
      have hd : T.toArray.toList.length = d := by simp
      obtain ⟨sT, rfl⟩ : ∃ sT : Tensor Nat [d], stride = fun j => sT.getScalar (Fin.cast hd j) :=
        ⟨Tensor.ofFn fun j => stride (Fin.cast hd.symm j), by funext j; simp⟩
      obtain ⟨lT, rfl⟩ : ∃ lT : Tensor Nat [d], padLow = fun j => lT.getScalar (Fin.cast hd j) :=
        ⟨Tensor.ofFn fun j => padLow (Fin.cast hd.symm j), by funext j; simp⟩
      obtain ⟨hT, rfl⟩ : ∃ hT : Tensor Nat [d], padHigh = fun j => hT.getScalar (Fin.cast hd j) :=
        ⟨Tensor.ofFn fun j => padHigh (Fin.cast hd.symm j), by funext j; simp⟩
      obtain ⟨dT, rfl⟩ : ∃ dT : Tensor Nat [d], dilation = fun j => dT.getScalar (Fin.cast hd j) :=
        ⟨Tensor.ofFn fun j => dilation (Fin.cast hd.symm j), by funext j; simp⟩
      have h₁ := Shape.size_eq_of_expandAxis hlead hx
      -- The rule's output, flattened, is `Conv.forward` on the input read at `(N, C, T...)`.
      have hF : flatOfSome ⟨_, (rule.forward (Tensor.map value K, Tensor.map value b, x, ())).1⟩ =
          flatOfSome ⟨_, Conv.forward lT hT hlen groups valid (Tensor.map value K)
            (Tensor.map value b) (Tensor.reshape x _ h₁)⟩ := by
        rw [Op.rule?_conv] at hs
        cases hs
        refine Eq.trans (flatOfSome_reshape _ (Shape.size_conv_expandAxis hlead hy)) (Eq.trans ?_
          (flatOfSome_castShape _ (Shape.conv_channelsFirst_dilated T KT sT dT lT hT)).symm)
        rfl
      have hstr : strides = sT.toArray.toList := map_finRange_getScalar hd sT
      have hdil : dilations = dT.toArray.toList := map_finRange_getScalar hd dT
      have hpad : pads = lT.toArray.toList := map_finRange_getScalar hd lT
      have hout : outSp = (outSpatialDilated T KT sT dT lT hT).toArray.toList :=
        map_finRange_slidingWindow hd T KT sT dT lT hT
      have hsz : ∀ l, size l = Shape.size l := fun l =>
        (Shape.foldl_mul_eq_size l 1).trans (Nat.one_mul _)
      have hfl : ∀ l (c : Shape.Coord l), flat l (Shape.Coord.toList _ c) =
          (Coord.linearize c).val := fun l c => (foldl_zip_toList l c 0).trans (by simp)
      rw [hstr, hdil, hpad, hout] at hfold
      rw [hout, hsz] at hYd
      rw [hsz] at hXd
      let xf : Nat → ℝ := fun j => getAtOrZero (Tensor.reshape x [_] (Shape.size_vector _).symm) [j]
      let mf : Nat → ℝ := fun o => getAtOrZero (flatOfSome ⟨_, Conv.forward lT hT hlen groups valid
            (Tensor.map value K) (Tensor.map value b) (Tensor.reshape x _ h₁)⟩).tensor [o]
      -- The coefficients and the constant interval accumulated so far enclose a `g` and an `e`
      -- with `g · x + e = R`.
      let Rel : PartialCoefficients α X.dim × Interval α → ℝ → Prop := fun acc R =>
        ∃ g e, PartialCoefficients.Encloses acc.1 g ∧ value acc.2.lo ≤ e ∧ e ≤ value acc.2.hi ∧
          Directed.dot X.dim g xf + e = R
      -- `Rel` holds through the fold over the batch index, output channel and output position,
      -- with `R` the sum of `a o * (conv x) o` so far.
      have key : Rel (cx, c') ((List.range N).foldl (fun R n => (List.range O).foldl
          (fun R oc => Conv.foldlIndices (outSpatialDilated T KT sT dT lT
              hT).toArray.toList R fun R outIdx =>
            R + a ((n * O + oc) * size (outSpatialDilated T KT sT dT lT hT).toArray.toList + flat
                (outSpatialDilated T KT sT dT lT hT).toArray.toList outIdx) *
              mf ((n * O + oc) * size (outSpatialDilated T KT sT dT lT hT).toArray.toList + flat
                  (outSpatialDilated T KT sT dT lT hT).toArray.toList outIdx)) R) 0) := by
        rw [← hfold]
        refine List.foldl_rel ⟨fun _ => 0, 0, PartialCoefficients.encloses_full X.dim,
          by simp [init, LawfulBoundOps.toReal_zero],
          by simp [init, LawfulBoundOps.toReal_zero], by simp [Directed.dot, dotProduct]⟩ ?_
        intro n hn acc R hrel
        refine List.foldl_rel hrel ?_
        intro oc hoc acc R hrel
        refine Conv.foldlIndices_rel_coord Rel
            (outSpatialDilated T KT sT dT lT hT).toArray.toList hrel
            ?_
        intro cout acc R hrel
        obtain ⟨cxa, ca⟩ := acc
        obtain ⟨g, e, hpe, he₁, he₂, hR⟩ := hrel
        dsimp only
        have hn' : n < N := List.mem_range.mp hn
        have hoc' : oc < O := List.mem_range.mp hoc
        have hP : size (outSpatialDilated T KT sT dT lT hT).toArray.toList = Shape.size
            (outSpatialDilated T KT sT dT lT hT).toArray.toList := hsz
                (outSpatialDilated T KT sT dT lT hT).toArray.toList
        have hflo := hfl (outSpatialDilated T KT sT dT lT hT).toArray.toList cout
        have hlo : (Coord.linearize (s := O :: (outSpatialDilated T KT sT dT lT
            hT).toArray.toList) (⟨oc, hoc'⟩, cout)).val =
            (Coord.linearize cout).val + Shape.size (outSpatialDilated T KT sT dT lT
                hT).toArray.toList * oc := by
          have hl := Coord.linearize_cons_val (n := O) (s :=
              (outSpatialDilated T KT sT dT lT hT).toArray.toList)
            ⟨oc, hoc'⟩ cout
          rw [hl]
        have ho : (n * O + oc) * size (outSpatialDilated T KT sT dT lT hT).toArray.toList + flat
            (outSpatialDilated T KT sT dT lT hT).toArray.toList (Shape.Coord.toList
                (outSpatialDilated T KT sT dT lT hT).toArray.toList cout) =
            (Coord.linearize (s := N :: O :: (outSpatialDilated T KT sT dT lT
                hT).toArray.toList) (⟨n, hn'⟩, ⟨oc, hoc'⟩, cout)).val := by
          have hl := Coord.linearize_cons_val (n := N) (s := O ::
              (outSpatialDilated T KT sT dT lT hT).toArray.toList) ⟨n, hn'⟩ (⟨oc, hoc'⟩, cout)
          rw [hP, hflo, hl, hlo]
          simp only [Shape.size_cons]
          ring
        have hlt : (n * O + oc) * size (outSpatialDilated T KT sT dT lT hT).toArray.toList + flat
            (outSpatialDilated T KT sT dT lT hT).toArray.toList (Shape.Coord.toList
                (outSpatialDilated T KT sT dT lT hT).toArray.toList cout) < aY.dim := by
          rw [hYd, hP, hflo]
          have h := Nat.mul_add_lt_mul_of_lt_of_lt (Nat.mul_add_lt_mul_of_lt_of_lt hn' hoc')
            (Coord.linearize cout).isLt
          rwa [Nat.mul_comm _ n, Nat.mul_comm, Nat.mul_assoc] at h
        have hao := ha.2 ⟨_, ha.1 ▸ hlt⟩
        have hmf : mf ((n * O + oc) * size (outSpatialDilated T KT sT dT lT hT).toArray.toList +
            flat (outSpatialDilated T KT sT dT lT hT).toArray.toList (Shape.Coord.toList _ cout)) =
            Conv.forward lT hT hlen groups valid (Tensor.map value K) (Tensor.map value b)
              (Tensor.reshape x _ h₁) (⟨n, hn'⟩, ⟨oc, hoc'⟩, cout) := by
          simp only [mf, flatOfSome]
          rw [ho, Tensor.getAtOrZero_reshape_linearize]
        -- An output entry adds its bias term to the constant, then one tap per input channel of
        -- its group and kernel offset.
        rw [hmf, Conv.forward_apply]
        refine bias_step he₁ he₂ hR hao (getAtOrZero_map_toReal b [oc]).symm ?_
        let Rin : PartialCoefficients α X.dim → ℝ → Prop := fun cxb accb => ∃ g',
            PartialCoefficients.Encloses cxb g' ∧
            Directed.dot X.dim g' xf =
            Directed.dot X.dim g xf + a ((n * O + oc) * size (outSpatialDilated T KT
                sT dT lT hT).toArray.toList +
                    flat (outSpatialDilated T KT sT dT lT hT).toArray.toList
              (Shape.Coord.toList _ cout)) * accb
        refine foldl_range_rel Rin (C / groups) ⟨g, hpe, by ring⟩ ?_
        intro lc cxb accb hrel
        refine Conv.foldlIndices_rel_coord Rin KT.toArray.toList hrel ?_
        intro ck cxk acck hk
        obtain ⟨g₁, hpe₁, hd₁⟩ := hk
        dsimp only [Rin]
        -- A tap with no input index adds nothing, one in bounds adds its kernel entry times
        -- `a o` to that input's coefficient, and one in the padding reads `0`.
        cases hmk : Conv.dilatedInputIndex? (Shape.Coord.toList
            (outSpatialDilated T KT sT dT lT hT).toArray.toList cout)
            (Shape.Coord.toList KT.toArray.toList ck) sT.toArray.toList dT.toArray.toList
            lT.toArray.toList with
        | none => exact ⟨g₁, hpe₁, by rw [hd₁]; ring⟩
        | some inIdx =>
          dsimp only
          split
          · next hinb =>
            have hlenIn : inIdx.length = T.toArray.toList.length := by
              rw [length_dilatedInputIndex? hmk, Shape.Coord.length_toList]
              simp [hd]
            obtain ⟨cin, rfl⟩ := exists_toList _ inIdx hlenIn hinb
            have hic : oc / (O / groups) * (C / groups) + lc.val < C :=
              packedChannel_lt hg hoc' lc.isLt
            -- The flat index of an input tap is below `X.dim`, so the tap is accumulated.
            split
            rotate_left
            · next hj =>
              exfalso
              apply hj
              rw [hsz, hfl, hXd]
              have h := Nat.mul_add_lt_mul_of_lt_of_lt (Nat.mul_add_lt_mul_of_lt_of_lt hn' hic)
                (Coord.linearize cin).isLt
              rwa [Nat.mul_comm _ n, Nat.mul_comm, Nat.mul_assoc] at h
            rename_i hj
            refine PartialCoefficients.add_tap hpe₁ hd₁ hj hao ?_ ?_
            · have h := Op.Directed.getAtOrZero_unstack_reshape x h₁ ⟨n, hn'⟩
                ((⟨_, hic⟩, cin) : Shape.Coord (C :: T.toArray.toList))
              refine h.trans ?_
              show getAtOrZero _ [_] = getAtOrZero _ [_]
              congr 2
              have hl := Coord.linearize_cons_val (n := C)
                (s := T.toArray.toList) ⟨_, hic⟩ cin
              rw [hl, hsz, hfl]
              simp only [Shape.size_cons]
              ring
            · exact getAtOrZero_map_toReal K _
          · next hinb =>
            refine padding_tap hpe₁ hd₁ ?_
            refine getAtOrZero_eq_zero_of_not_all (l := C :: T.toArray.toList) _ fun h => hinb ?_
            simp only [List.zip_cons_cons, List.all_cons, Bool.and_eq_true] at h
            exact h.2
      -- The final accumulator gives `a'` and `d`; the fold's sum is the pairing with the output.
      obtain ⟨g, e, hpe, he₁, he₂, hR⟩ := key
      refine ⟨g, e, fun B hB => by rw [← hX]; exact PartialCoefficients.toBox?_encloses hpe hB,
        fun h y => by
            rw [← hX]; exact PartialCoefficients.dot_eq_zero_of_toBox?_eq_none
                hpe h y, he₁, he₂, ?_⟩
      have hY : ∀ o, (rule.forward (Tensor.map value K, Tensor.map value b, x, ())).1 o =
          mf (Coord.linearize o).val := fun o => by
        rw [← Tensor.getAtOrZero_reshape_linearize _ o]
        exact congrArg (fun F : FlatTensor ℝ => getAtOrZero F.tensor [(Coord.linearize o).val]) hF
      have hx' : ∀ j, x j = xf (Coord.linearize j).val := fun j =>
        (Tensor.getAtOrZero_reshape_linearize x j).symm
      simp only [hY, hx']
      rw [← dot_eq_sum_coord, ← dot_eq_sum_coord, ← hX, hR]
      simp only [Directed.dot, dotProduct, Function.comp_apply]
      rw [Fin.sum_univ_eq_sum_range (fun i => a i * mf i), ← ha.1, hYd, sum_range_channels]
      simp only [Conv.foldlIndices_add, foldl_range_add, hsz, hfl, zero_add]
    · cases hback
  · cases hback

/-- Two tensors with the same flat value pair the same with coefficients read at the row-major
index of each entry. -/
theorem sum_coord_eq_of_flat {t t' : Shape} (a : Nat → ℝ) {y : Tensor ℝ t} {y' : Tensor ℝ t'}
    (h : flatOfSome ⟨t, y⟩ = flatOfSome ⟨t', y'⟩) :
    ∑ c : t.Coord, a (Coord.linearize c).val * y c =
      ∑ c : t'.Coord, a (Coord.linearize c).val * y' c := by
  have e : ∀ {u : Shape} (z : Tensor ℝ u), ∑ c : u.Coord, a (Coord.linearize c).val * z c =
      Directed.dot (flatOfSome ⟨u, z⟩).shape a
        fun i => getAtOrZero (flatOfSome ⟨u, z⟩).tensor [i] := fun {u} z => by
    show _ = Directed.dot u.size a _
    rw [dot_eq_sum_coord]
    simp only [flatOfSome, Tensor.getAtOrZero_reshape_linearize]
  rw [e, e, h]

/-- Coefficients paired with a tensor are the permuted coefficients paired with the permuted tensor
(`Tensor.dot_permute_left`). -/
theorem sum_coord_permute {s out : Shape} (σ : Equiv.Perm (Fin s.rank)) (hout : out = s.permute σ)
    {a a' : Nat → ℝ} {A : Tensor ℝ s} (hA : ∀ c, A c = a (Coord.linearize c).val)
    (ha' : ∀ c, a' (Coord.linearize c).val = Tensor.permute A σ out hout c) (Z : Tensor ℝ s) :
    ∑ c : s.Coord, a (Coord.linearize c).val * Z c =
      ∑ c : out.Coord, a' (Coord.linearize c).val * Tensor.permute Z σ out hout c := by
  have h := Tensor.dot_permute_left Z σ hout (Tensor.permute A σ out hout)
  rw [Tensor.permute_unpermute] at h
  simp only [ha', ← hA]
  simpa only [Tensor.dotProduct, mul_comm] using h.symm

/-- The coefficients `convBackward?` gives in any layout enclose the adjoint of the real
convolution: `channelsFirstConvBackward?_sound` in PyTorch's layout `dims.atPositions` on the
permuted output coefficient, the permuted input and the kernel permuted into position order
(`Tensor.convBias_atPositions`), with the pairings carried through the permutations
(`sum_coord_permute`). -/
theorem convBackward?_sound {s k : Shape} {r : Nat} {dims : Shape.ConvDims s k r}
    {stride padLow padHigh dilation : Fin r → Nat} {groups : Nat} {lead xs ys : Shape}
    {hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size}
    {hx : xs = s.expandAxis (dims.input ⟨0, by omega⟩) lead}
    {hy : ys = (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1).expandAxis
      (dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨0, by omega⟩) lead}
    {valid : dims.Valid stride (fun _ => 1) dilation groups 1} {rule : Op.Rule ℝ _ _}
    (hs : (Op.conv dims stride padLow padHigh dilation groups hlead hx hy valid).rule? (α := ℝ) =
      some rule)
    {K : Tensor α k} {b : Tensor α [k.extent (dims.kernel ⟨0, by omega⟩)]} {X aY : FlatBox α}
    {aX : Option (FlatBox α)} {c : Interval α}
    (hback : convBackward? dims stride padLow padHigh dilation groups K b X aY =
      some (aX, c))
    (hX : X.dim = xs.size) {a : Nat → ℝ} (ha : RowEncloses aY ys.size a) (x : Tensor ℝ xs) :
    ∃ (a' : Nat → ℝ) (d : ℝ), (∀ B, aX = some B → RowEncloses B xs.size a') ∧
      (aX = none → ∀ y, Directed.dot xs.size a' y = 0) ∧ value c.lo ≤ d ∧ d ≤ value c.hi ∧
      ∑ o : ys.Coord, a (Coord.linearize o).val *
          (rule.forward (Tensor.map value K, Tensor.map value b, x, ())).1 o =
        ∑ j : xs.Coord, a' (Coord.linearize j).val * x j + d := by
  rw [Op.rule?_conv] at hs
  cases hs
  simp only [convBackward?, Option.bind_eq_bind, Option.bind_eq_some_iff] at hback
  obtain ⟨aY', hY', ⟨aX', c'⟩, hcf, hback⟩ := hback
  have hi := s.atPositions_eq_permute dims.input
  have hO := Shape.conv_atPositions dims stride padLow padHigh (fun _ => 1) dilation 1
  have hlead' : (s.atPositions dims.input).extent (dims.atPositions.input ⟨0, by omega⟩) =
      lead.size := hlead
  -- The output coefficient as a tensor, permuted into position order.
  have hyO := Shape.size_conv_expandAxis hlead hy
  obtain ⟨A, hA⟩ : ∃ A : Tensor ℝ (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1),
      ∀ o, A o = a (Coord.linearize o).val := ⟨Tensor.ofCoordFn _, Tensor.get_ofCoordFn _⟩
  have hAY := Op.Directed.permuteBox?_encloses (Op.Directed.encloses_of_coord
    (ha.1.trans hyO.symm) fun o => by rw [hA]; exact ha.2 ⟨_, hyO ▸ (Coord.linearize o).isLt⟩) hY'
  obtain ⟨aC, haC⟩ : ∃ aC : Nat → ℝ, ∀ i,
      aC i = getAtOrZero (flatOfSome ⟨_, Tensor.permute A _ _ hO⟩).tensor [i] := ⟨_, fun _ => rfl⟩
  have haC' : ∀ o, aC (Coord.linearize o).val = Tensor.permute A _ _ hO o := fun o => by
    rw [haC]
    exact Tensor.getAtOrZero_reshape_linearize _ o
  -- The rule in PyTorch's layout on the permuted input.
  have hX' := hX.trans ((Shape.size_eq_of_expandAxis hlead hx).trans
    ((Shape.size_permute s _).symm.trans ((congrArg Shape.size hi).symm.trans
      (Shape.size_eq_of_expandAxis hlead' rfl).symm)))
  obtain ⟨a'', d, hrow, hnone, hd₁, hd₂, hsum⟩ := channelsFirstConvBackward?_sound
    (Op.rule?_conv dims.atPositions stride padLow padHigh dilation groups hlead' rfl rfl
      valid.atPositions) hcf hX'
    ((Op.Directed.rowEncloses_width (Shape.size_conv_expandAxis hlead' rfl) hAY).congr
      fun i => haC i)
    (Tensor.reshape (Tensor.permute (Tensor.reshape x s (Shape.size_eq_of_expandAxis hlead hx))
      (Shape.positionPerm dims.input) _ hi) _ (Shape.size_eq_of_expandAxis hlead' rfl).symm)
  have hK : Tensor.map value (Tensor.permute K (Shape.positionPerm dims.kernel) _
      (k.atPositions_eq_permute _)) = Tensor.permute (Tensor.map value K)
        (Shape.positionPerm dims.kernel) _ (k.atPositions_eq_permute _) :=
    Tensor.ext fun c => by simp only [Tensor.map_apply, Tensor.permute_apply]
  have hc := Tensor.convBias_atPositions dims
    (Tensor.reshape x s (Shape.size_eq_of_expandAxis hlead hx)) (Tensor.map value K)
    (Tensor.map value b) stride padLow padHigh (fun _ => 1) dilation groups 1 valid
  dsimp only at hsum
  rw [hK] at hsum
  erw [hc] at hsum
  rw [sum_coord_eq_of_flat aC (flatOfSome_reshape _ _),
    sum_coord_eq_of_flat a'' (flatOfSome_reshape _ _)] at hsum
  -- The pairing with the output, carried to the pairing in PyTorch's layout.
  have key : ∑ o : ys.Coord, a (Coord.linearize o).val *
      (Tensor.reshape (Tensor.conv (Tensor.reshape x s (Shape.size_eq_of_expandAxis hlead hx))
          (Tensor.map value K) dims stride padLow padHigh (fun _ => 1) dilation groups 1 valid +
        Tensor.broadcast (Tensor.map value b)
          (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1)
          (fun _ => dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨1, by omega⟩)
          (dims.broadcastDims_conv stride padLow padHigh (fun _ => 1) dilation 1))
        ys (Shape.size_conv_expandAxis hlead hy)) o =
      ∑ j : (s.atPositions dims.input).Coord, a'' (Coord.linearize j).val *
        Tensor.permute (Tensor.reshape x s (Shape.size_eq_of_expandAxis hlead hx))
          (Shape.positionPerm dims.input) _ hi j + d := by
    rw [sum_coord_eq_of_flat a (flatOfSome_reshape _ _), sum_coord_permute _ hO hA haC']
    exact hsum
  obtain ⟨A'', hA''⟩ : ∃ A'' : Tensor ℝ (s.atPositions dims.input),
      ∀ j, A'' j = a'' (Coord.linearize j).val := ⟨Tensor.ofCoordFn _, Tensor.get_ofCoordFn _⟩
  cases aX' with
  | none =>
    simp only [pure, Option.some.injEq, Prod.mk.injEq] at hback
    obtain ⟨rfl, rfl⟩ := hback
    refine ⟨0, d, fun B hB => (by cases hB), fun _ _ => (by simp [Directed.dot]), hd₁, hd₂, ?_⟩
    have h0 := hnone rfl fun i => getAtOrZero (flatOfSome ⟨_, Tensor.permute
      (Tensor.reshape x s (Shape.size_eq_of_expandAxis hlead hx)) (Shape.positionPerm dims.input)
        _ hi⟩).tensor [i]
    rw [Shape.size_eq_of_expandAxis hlead' rfl, dot_eq_sum_coord] at h0
    simp only [flatOfSome, Tensor.getAtOrZero_reshape_linearize] at h0
    rw [key, h0]
    simp
  | some B' =>
    simp only [Option.bind_eq_some_iff, pure, Option.some.injEq, Prod.mk.injEq] at hback
    obtain ⟨B, hB, rfl, rfl⟩ := hback
    obtain ⟨a', ha'⟩ : ∃ a' : Nat → ℝ, ∀ i, a' i = getAtOrZero (flatOfSome ⟨s, Tensor.permute A''
        (Shape.unpermute _ _ hi) s (Shape.permute_unpermute _ _ hi).symm⟩).tensor [i] :=
      ⟨_, fun _ => rfl⟩
    have ha'' : ∀ j, a' (Coord.linearize j).val = Tensor.permute A'' (Shape.unpermute _ _ hi) s
        (Shape.permute_unpermute _ _ hi).symm j := fun j => by
      rw [ha']
      exact Tensor.getAtOrZero_reshape_linearize _ j
    have hB' := Op.Directed.permuteBox?_encloses (Op.Directed.encloses_of_coord
      ((hrow B' rfl).1.trans (Shape.size_eq_of_expandAxis hlead' rfl)) fun j => by
        rw [hA'']
        exact (hrow B' rfl).2 ⟨_, by
          rw [Shape.size_eq_of_expandAxis hlead' rfl]; exact (Coord.linearize j).isLt⟩) hB
    refine ⟨a', d, fun B₀ hB₀ => ?_, fun h => (by cases h), hd₁, hd₂, ?_⟩
    · cases hB₀
      exact (Op.Directed.rowEncloses_width (Shape.size_eq_of_expandAxis hlead hx).symm hB').congr
        fun i => ha' i
    · rw [key, sum_coord_permute (Shape.unpermute _ _ hi) (Shape.permute_unpermute _ _ hi).symm
        hA'' ha'', Tensor.permute_unpermute, sum_coord_eq_of_flat a' (flatOfSome_reshape _ _)]

/-- A convolution with constant kernel and bias passes its transposed coefficient to its input and
its bias term to the constant. -/
theorem conv_sound {dims : Nat → Nat} {v : Nat → Nat → ℝ} {input k : Nat}
    {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) {p : Nat} (hp : p < k)
    {s k' : Shape} {r : Nat} {cd : Shape.ConvDims s k' r}
    {stride padLow padHigh dilation : Fin r → Nat} {groups : Nat} {lead xs ys : Shape}
    {hlead : s.extent (cd.input ⟨0, by omega⟩) = lead.size}
    {hx : xs = s.expandAxis (cd.input ⟨0, by omega⟩) lead}
    {hy : ys = (s.conv k' cd stride padLow padHigh (fun _ => 1) dilation 1).expandAxis
      (cd.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨0, by omega⟩) lead}
    {valid : cd.Valid stride (fun _ => 1) dilation groups 1}
    {K : Tensor α k'} {b : Tensor α [k'.extent (cd.kernel ⟨0, by omega⟩)]} {X aY : FlatBox α}
    {aX : Option (FlatBox α)} {c : Interval α}
    (hback : convBackward? cd stride padLow padHigh dilation groups K b X aY =
      some (aX, c))
    (hX : X.dim = dims p) (hdp : dims p = xs.size) (hdk : dims k = ys.size)
    (heq : ∀ rule, (Op.conv cd stride padLow padHigh dilation groups hlead hx hy valid).rule?
        (α := ℝ) = some rule → ∀ x : Tensor ℝ xs, (∀ c, x c = v p (Coord.linearize c).val) →
      ∀ c, v k (Coord.linearize c).val =
        (rule.forward (Tensor.map value K, Tensor.map value b, x, ())).1 c)
    {a : Nat → ℝ} (ha : RowEncloses aY (dims k) a) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims k) a (v k))
      (addConstant (match aX with | some B => State.addCoefficient st p B | none => st)
        c.lo c.hi) := by
  obtain ⟨rule, hs⟩ : ∃ rule, (Op.conv cd stride padLow padHigh dilation groups hlead hx
      hy valid).rule? (α := ℝ) = some rule := ⟨_, Op.rule?_conv ..⟩
  obtain ⟨x, hx'⟩ : ∃ x : Tensor ℝ xs, ∀ c, x c = v p (Coord.linearize c).val :=
    ⟨Tensor.ofCoordFn _, Tensor.get_ofCoordFn _⟩
  obtain ⟨a', d, hB, hnone, hd₁, hd₂, hdot⟩ := convBackward?_sound hs hback (hX.trans hdp)
    (by rw [← hdk]; exact ha) x
  have hdot' : Directed.dot (dims k) a (v k) = Directed.dot (dims p) a' (v p) + d := by
    rw [hdk, hdp, dot_eq_sum_coord, dot_eq_sum_coord]
    simp only [heq rule hs x hx', ← hx']
    exact hdot
  cases aX with
  | none =>
    refine Or.inr ⟨rfl, ?_⟩
    have hr := represents_addConstant h c.lo c.hi d ⟨hd₁, hd₂⟩
    rwa [hdot', hdp, hnone rfl, zero_add]
  | some B =>
    refine Or.inr ⟨State.addCoefficient_size .., ?_⟩
    have hr := represents_add h p (by omega) (mem_pending_of_lt hp) B a'
      (by rw [hdp]; exact hB B rfl)
    have hr' := represents_addConstant hr c.lo c.hi d ⟨hd₁, hd₂⟩
    rwa [hdot', ← add_assoc]

/-- The boxes of a list of references, when all exist, have their nodes' widths. -/
theorem mapM_box?_dim {G : IR.Graph} {P : IR.Payload α}
    {ibp : Array (Option (FlatBox α))} {ctx : AffineContext} {dims : Nat → Nat}
    {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v) :
    ∀ {l : List IR.Ref} {boxes : List (FlatBox α)}, l.mapM (box? ibp) = some boxes →
      boxes.length = l.length ∧
        ∀ j (h₁ : j < boxes.length) (h₂ : j < l.length), boxes[j].dim = dims l[j].node
  | [], boxes, h => by
    simp only [List.mapM_nil, Option.pure_def, Option.some.injEq] at h
    subst h
    simp
  | r :: l, boxes, h => by
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at h
    obtain ⟨B, hB, bs, hbs, rfl⟩ := h
    obtain ⟨hlen, hdim⟩ := mapM_box?_dim hG hbs
    refine ⟨by simp [hlen], fun j h₁ h₂ => ?_⟩
    cases j with
    | zero => exact (box?_encloses hG hB).1
    | succ j => exact hdim j (by simpa using h₁) (by simpa using h₂)

/-- A concatenation passes each block of the coefficient to the reference it came from. -/
theorem cat_sound {dims : Nat → Nat} {v : Nat → Nat → ℝ} {input k : Nat}
    {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) (layout : CROWN.CatLayout) (parents : List Nat)
    (hsize : parents.length = layout.lengths.length) (hpar : ∀ p ∈ parents, p < k)
    (hdim : ∀ j : Fin layout.lengths.length,
      dims parents.toArray[j.val]! = (layout.parentShape j).size)
    (hy : ∀ (j : Fin layout.lengths.length) (i : Fin (layout.parentShape j).size),
      v k (layout.flatEquiv ⟨j, i⟩).val = v parents.toArray[j.val]! i.val)
    {aY : FlatBox α} {a : Nat → ℝ} (ha : RowEncloses aY (dims k) a)
    {cs : Array (FlatBox α)} (hc : catBackward? layout aY = some cs) :
    SweepInvariant dims v input st.coeffs.size k (z + Directed.dot (dims k) a (v k))
      ((parents.zip cs.toList).foldl (fun state e => State.addCoefficient state e.1 e.2) st) := by
  have hd : dims k = layout.outputShape.size := by
    unfold catBackward? at hc
    split at hc
    · next hw => exact ha.1.symm.trans hw
    · cases hc
  rw [hd] at ha ⊢
  have hr := represents_cat h layout parents.toArray (by simpa using hsize)
    (fun p hp => by have := hpar p (by simpa using hp); omega)
    (fun p hp => mem_pending_of_lt (hpar p (by simpa using hp))) hdim ha hy hc
  refine Or.inr ⟨by rw [← List.foldl_toArray]; exact addParents_size .., ?_⟩
  rw [← Array.foldl_toList, Array.toList_zip, List.toList_toArray] at hr
  exact hr

/-- The shared rules are sound in each direction at operator node `k` when its real equation holds.

The proof takes the arms of `affineRule` by operator and reference list. A detach or reshape of one
reference passes the coefficient to it, a sum of two references passes it to both, and a difference
of two references passes it to the first and its negation to the second. A linear layer of weight,
bias and input passes its transposed coefficient to the input and its bias term to the constant, and
so does a convolution of kernel, bias and input with its transposed convolution. A left-fold sum of
one reference over any axes, a concatenation, a slice of one reference along any axes with any steps
and a permutation of the axes of one reference pass their transposed coefficients to their
references. Each rule fails when a lookup or a width check fails, and a failed state satisfies the
invariant trivially. Gather, scatter, pad, flip, contract, log-softmax, the cumulative sums,
products, maxima and minima, sort, top-k and custom operators fail with any references. Every other
case calls `consumeAt`, which discharges the coefficient against the node's box and fails when the
node has no box: a sum in another order, every other operator, and a copy, sum, difference, linear
layer, axis sum, slice, permutation or convolution with another reference list. -/
theorem affineRule_sound [Op.Capabilities α] (dir : BoundDirection)
    {G : IR.Graph} {P : IR.Payload α} {ibp : Array (Option (FlatBox α))} {ctx : AffineContext}
    {dims : Nat → Nat} {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v) {input k : Nat}
    (heq : ∀ o refs, G.nodes[k]? = some (.op o refs) → Equation G P dims v k o refs.toList) :
    RuleSound dir G (affineRule G P ibp) dims v input k := by
  intro o refs hnode _ st z aY a hk h ha
  refine BoundDirection.SweepInvariant.of_eq ?_
  obtain ⟨hlt, -⟩ := Array.getElem?_eq_some_iff.mp hnode
  have hpar : ∀ r ∈ refs.toList, r.node < k := fun r hr =>
    hG.topo k hlt o refs hnode r (Array.mem_toList_iff.mp hr)
  have hop := heq o refs hnode
  generalize refs.toList = l at hpar hop
  -- Per operator: with a parent count the rule does not match, the coefficients are discharged
  -- against the node's box (`consumeAt_sound`), and a failing rule keeps the invariant.
  obtain ⟨ins, outs, op⟩ := o
  cases op <;> (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›)
  case linear =>
    rcases l with _ | ⟨rW, _ | ⟨rb, _ | ⟨rx, _ | ⟨r₄, l⟩⟩⟩⟩
    all_goals try exact consumeAt_sound hG h ha
    unfold affineRule
    dsimp only
    split
    · next W b hW hb =>
      exact linear_sound h hk (hpar _ (by simp)) (hop W b hW hb) ha
    · exact Or.inl rfl
  case reduce s rop axes kd _ order =>
    cases rop <;> cases order <;> rcases l with _ | ⟨r, _ | ⟨r₂, l⟩⟩
    all_goals try exact consumeAt_sound hG h ha
    unfold affineRule
    dsimp only
    split
    · next aX hX => exact sum_sound h hk (hpar _ (by simp)) hop.1 hop.2 ha hX
    · exact Or.inl rfl
  case cat s dim sizes =>
    unfold affineRule
    dsimp only
    split
    · next parts hc =>
      split at hc
      · next hlen =>
        simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hc
        obtain ⟨boxes, hboxes, hc⟩ := hc
        split at hc
        · next hall =>
          simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hc
          obtain ⟨cs, hcs, rfl⟩ := hc
          have hlen' : l.length = sizes.length := beq_iff_eq.mp hlen
          obtain ⟨hbl, hbd⟩ := mapM_box?_dim hG hboxes
          refine cat_sound h hk (catLayout s dim.val sizes) (l.map (·.node))
            (by simpa [catLayout] using hlen')
            (fun p hp => by
              obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hp
              exact hpar r hr)
            (fun j => ?_) (hop hlen') ha hcs
          -- Part `j`'s box has the dimension of parent `j`.
          have hj : j.val < l.length := by
            have := j.isLt; simp only [catLayout] at this; omega
          have hj' : j.val < boxes.length := by omega
          have hmem : (boxes[j.val], j) ∈
              boxes.zip (List.finRange (catLayout s dim.val sizes).lengths.length) := by
            have hz : j.val <
                (boxes.zip (List.finRange (catLayout s dim.val sizes).lengths.length)).length := by
              simp only [List.length_zip, List.length_finRange]; omega
            have := List.getElem_mem hz
            simpa only [List.getElem_zip, List.getElem_finRange, Fin.cast_mk, Fin.eta] using this
          have hB := List.all_eq_true.mp hall _ hmem
          simp only [beq_iff_eq] at hB
          rw [← hB, hbd j.val hj' hj,
            getElem!_pos (c := (l.map (·.node)).toArray) (i := j.val) (by simpa using hj)]
          simp
        · simp at hc
      · simp at hc
    · exact Or.inl rfl
  case slice s axes starts stops steps hv =>
    rcases l with _ | ⟨r, _ | ⟨r₂, l⟩⟩
    all_goals try exact consumeAt_sound hG h ha
    unfold affineRule
    dsimp only
    split
    · next aX hX => exact slice_sound h hk (hpar _ (by simp)) hop.1 hop.2 ha hX
    · exact Or.inl rfl
  case permute s σ out hout =>
    rcases l with _ | ⟨r, _ | ⟨r₂, l⟩⟩
    all_goals try exact consumeAt_sound hG h ha
    unfold affineRule
    dsimp only
    split
    · next aX hX => exact permute_sound h hk (hpar _ (by simp)) hout hop.1 hop.2 ha hX
    · exact Or.inl rfl
  case conv s k' r cd stride padLow padHigh dilation groups lead xs ys hlead hx hy valid =>
    rcases l with _ | ⟨rK, _ | ⟨rb, _ | ⟨rx, _ | ⟨r₄, l⟩⟩⟩⟩
    all_goals try exact consumeAt_sound hG h ha
    unfold affineRule
    dsimp only
    split
    · next aX c hback =>
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hback
      obtain ⟨K, hK, b, hb, X, hXb, hc⟩ := hback
      obtain ⟨hdp, hdk, hy'⟩ := hop K b hK hb
      exact conv_sound h hk (hpar _ (by simp)) hc (box?_encloses hG hXb).1 hdp hdk hy' ha
    · exact Or.inl rfl
  -- The other operators: no rule, the copy rule, or the rules of `add` and `sub`.
  all_goals first
    | exact Or.inl rfl
    | exact consumeAt_sound hG h ha
    | rcases l with _ | ⟨r₁, _ | ⟨r₂, _ | ⟨r₃, l⟩⟩⟩ <;> first
        | exact consumeAt_sound hG h ha
        | exact copy_sound h hk (hpar _ (by simp)) hop ha
        | exact add_sound h hk (hpar _ (by simp)) (hpar _ (by simp)) hop ha
        | exact sub_sound h hk (hpar _ (by simp)) (hpar _ (by simp)) hop ha

/-- At a real point of the graph whose operator nodes satisfy their real equations, the reverse
sweep of the shared rules (`directedStep`) bounds the objective `obj · v out` between the values of
its lower and upper affine forms at the input's coordinates. -/
theorem directedSweep_encloses [Op.Capabilities α] {G : IR.Graph}
    {P : IR.Payload α} {ibp : Array (Option (FlatBox α))} {ctx : AffineContext}
    {dims : Nat → Nat} {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v)
    (heq : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      Equation G P dims v k o refs.toList)
    {out : Nat} {obj : FlatTensor α} (hobj : obj.shape = dims out)
    {lower upper : Linear α ctx.inputDim 1}
    (h : sweep (directedStep G P ibp ctx) G ctx ibp out obj = some (lower, upper)) :
    affineValue lower (fun i => v ctx.inputId i.val) ≤ objectiveValue dims v out obj ∧
      objectiveValue dims v out obj ≤ affineValue upper (fun i => v ctx.inputId i.val) :=
  sweep_encloses hG (fun dir k _ => affineRule_sound dir hG (heq k)) hobj h

end Lawful

end TorchLean.CROWN.Op
