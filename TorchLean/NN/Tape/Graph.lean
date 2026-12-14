/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Algebra
public import TorchLean.NN.TypedGraph.Data
public import TorchLean.NN.Tape.TensorContext

/-!
# Algebraic tape soundness

Reverse-mode soundness for SSA tapes over any commutative semiring. A `Graph` is an executable
`GraphData` with the proof `GraphData.IsAdjoint` that each node's VJP is the adjoint of its JVP
(`NodeData.IsAdjoint`), and `Graph.snoc` appends a `LawfulNode` in topological order.
`GraphData.jvpCtx_backpropCtx_adjoint` shows that the reverse pass `GraphData.backpropCtx` at one
run is the adjoint of `GraphData.jvpCtx` there for the context dot product `TensorPack.dotList`,
where every node satisfies its adjoint law at the context that reaches it
(`GraphData.IsAdjointAt`), and `Graph.jvpCtx_backpropCtx_adjoint` is its case for a `Graph`.
`GraphData.weakenMiddle` runs a graph over its inputs followed by a block `extra`: each node reads
the context without that block (`TensorPack.dropMiddle`) and its VJP is zero on that block
(`TensorPack.insertMiddle`, the adjoint of that projection for `dotList`), so the nodes keep their
adjoint laws (`GraphData.IsAdjoint.weakenMiddle`, `Graph.weakenMiddle`). Executable graphs carry no
proofs, and their reverse pass needs only `Add`. `NodeData` and `GraphData` are defined with their
evaluators in `TorchLean.NN.TypedGraph.Data`.

The analytic proofs of `TorchLean.NN.Tape.RealGraph.FDeriv` use this graph at `ℝ`, and the runtime
link `TorchLean.NN.Tape.Lowering` builds on it. No step uses real analysis, so the theorem holds as
well at exact backends such as `ℚ`.

## PyTorch correspondence / citations
PyTorch's reverse-mode engine has the same structure: the forward pass records a tape of nodes,
and the reverse pass adds each node's VJP into the gradients of its parents.
https://pytorch.org/docs/stable/autograd.html
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open Tensor (dotProduct)

noncomputable section

namespace TensorPack

variable {α : Type} [Storage α]
variable {ss : List Shape}

section

variable [CommSemiring α]

/-- The pairing of two contexts: the sum of the pairings `dot` of corresponding entries. -/
def dotList : {ss : List Shape} → TensorPack α ss → TensorPack α ss → α
  | [], .nil, .nil => 0
  | _ :: ss, .cons a as, .cons b bs => Tensor.dotProduct (α := α) a b + dotList (ss := ss) as bs

/-- Casting the left context along `h` gives the same dot product as casting the right one back
along `h.symm`. -/
theorem dotList_cast_left {ss₁ ss₂ : List Shape} (h : ss₁ = ss₂) (x : TensorPack α ss₁)
    (y : TensorPack α ss₂) :
    dotList (α := α) (Pack.cast h x) y =
      dotList (α := α) x (Pack.cast h.symm y) := by
  cases h
  rfl

/-- `dotList` is additive in its right argument, for the pack sum `TorchLean.TensorPack.add`. -/
theorem dotList_add_right {ss : List Shape} (x y z : TensorPack α ss) :
    dotList (α := α) x (TensorPack.add (α := α) y z) =
      dotList (α := α) x y + dotList (α := α) x z := by
  induction ss with
  | nil =>
    cases x; cases y; cases z; simp [dotList, TensorPack.add]
  | cons s ss ih =>
    cases x with
    | cons xh xt =>
      cases y with
      | cons yh yt =>
        cases z with
        | cons zh zt =>
          change Tensor.dotProduct xh (yh + zh) + dotList xt (TensorPack.add yt zt) = _
          rw [Tensor.dot_add_right, ih]
          simp only [dotList]
          ac_rfl

/-- The dot product of two `snoc` contexts is the dot product of their prefixes plus the dot
product of their last entries. -/
theorem dotList_snoc {ss : List Shape} {τ : Shape} (x y : TensorPack α ss)
    (a b : Tensor α τ) :
    dotList (α := α) (Pack.snoc (ss := ss) x a)
        (Pack.snoc (ss := ss) y b) =
      dotList (α := α) x y + Tensor.dotProduct (α := α) a b := by
  revert x y
  induction ss with
  | nil =>
    intro x y
    cases x; cases y
    simp [Pack.snoc, dotList]
  | cons s ss ih =>
    intro x y
    cases x with
    | cons xh xt =>
      cases y with
      | cons yh yt =>
        simp [Pack.snoc, dotList, ih, add_assoc]

/-- Dotting with the all-zero context on the right yields `0`. -/
theorem dotList_zero_right {ss : List Shape} (x : TensorPack α ss) :
    dotList (α := α) x (TensorPack.fill (0 : α) (ss := ss)) = 0 := by
  induction ss with
  | nil =>
    cases x
    simp [dotList, TensorPack.fill]
  | cons s ss ih =>
    cases x with
    | cons xh xt =>
      change Tensor.dotProduct xh (Tensor.full s 0) + dotList xt (TensorPack.fill 0) = 0
      rw [Tensor.dot_full_zero_right, ih, zero_add]

end

end TensorPack

namespace TensorPack

variable {α : Type} [Storage α]

section

variable [CommSemiring α]

/--
`single` is adjoint to `getIdx` for `dotList`: `⟪dx, single idx v⟫ = ⟪getIdx dx idx, v⟫`.
-/
theorem dotList_single {Γ : List Shape} {s : Shape}
    (dx : TensorPack α Γ) (idx : Idx Γ s) (v : Tensor α s) :
    TensorPack.dotList (α := α) dx (single idx v) =
      Tensor.dotProduct (α := α) (getIdx (α := α) dx idx) v := by
  obtain ⟨i, rfl⟩ := idx
  induction Γ with
  | nil => exact Fin.elim0 i
  | cons head shapes ih =>
    cases dx with
    | cons first rest =>
      obtain ⟨i, hi⟩ := i
      cases i with
      | zero =>
        simp [single, dotList, getIdx, Tensor.castShape, dotList_zero_right]
      | succ i =>
        simpa [single, dotList, getIdx, Tensor.castShape,
          Tensor.dot_full_zero_right] using
          ih rest ⟨i, Nat.lt_of_succ_lt_succ hi⟩ v

end

end TensorPack

namespace Tape.NodeData

/-- The local adjoint law: the node's JVP and VJP satisfy the dot-product identity. -/
def IsAdjoint {α Δ : Type} [Storage α] [CommSemiring α] {Γ : List Shape} {τ : Shape}
    (node : NodeData α Δ Γ τ) : Prop :=
  ∀ x dx d (δ : Tensor α τ),
    Tensor.dotProduct (α := α) (node.jvp x dx d) δ = TensorPack.dotList (α := α) dx (node.vjp x d δ)

/-- The adjoint law at one context `x` and environment `d`: the node's JVP and VJP there satisfy
the dot-product identity for every tangent and cotangent. -/
def IsAdjointAt {α Δ : Type} [Storage α] [CommSemiring α] {Γ : List Shape} {τ : Shape}
    (node : NodeData α Δ Γ τ) (x : TensorPack α Γ) (d : Δ) : Prop :=
  ∀ dx (δ : Tensor α τ),
    Tensor.dotProduct (α := α) (node.jvp x dx d) δ = TensorPack.dotList (α := α) dx (node.vjp x d δ)

/-- The adjoint law at every point holds at each point. -/
theorem IsAdjoint.at {α Δ : Type} [Storage α] [CommSemiring α] {Γ : List Shape} {τ : Shape}
    {node : NodeData α Δ Γ τ} (h : node.IsAdjoint) (x : TensorPack α Γ) (d : Δ) :
    node.IsAdjointAt x d :=
  fun dx δ => h x dx d δ

end Tape.NodeData

/--
Proof-carrying node: `NodeData` with its local adjointness law, the algebraic form of the
inner-product identity between JVP and VJP.
-/
structure Tape.LawfulNode {α : Type} [Storage α] [CommSemiring α]
    (Δ : Type) (Γ : List Shape) (τ : Shape)
    extends NodeData α Δ Γ τ where
  /-- The node's JVP and VJP satisfy the local dot-product adjoint identity. -/
  jvp_vjp_adjoint : toNodeData.IsAdjoint

namespace Tape.GraphData

variable {α : Type} [Storage α]
variable {Δ : Type}
variable {Γ : List Shape}

/-- Every node of the graph satisfies its local adjoint law `NodeData.IsAdjoint`. -/
def IsAdjoint [CommSemiring α] {ss : SnocList Shape} (g : GraphData α Δ Γ ss) : Prop :=
  g.All fun _ node => node.IsAdjoint

/-- Every node of the graph satisfies its adjoint law at the context that reaches it when the
graph runs on the inputs `x` at the environment `d` (`NodeData.IsAdjointAt`). -/
def IsAdjointAt [CommSemiring α] {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ)
    (d : Δ) : Prop :=
  g.All fun previous node => node.IsAdjointAt (GraphData.eval previous x d) d

/-- A graph whose nodes satisfy their adjoint laws everywhere satisfies them where it runs. -/
theorem IsAdjoint.at [CommSemiring α] {ss : SnocList Shape} {g : GraphData α Δ Γ ss}
    (h : g.IsAdjoint) (x : TensorPack α Γ) (d : Δ) : g.IsAdjointAt x d :=
  SnocGraph.All.imp (fun _ _ hnode => hnode.at _ d) h

end Tape.GraphData

/--
A proof-carrying tape/SSA graph: an executable graph whose nodes all satisfy the local adjoint law.

Nodes are appended in topological order and may reference any value computed earlier (fan-out
and sharing are allowed). This mirrors the structure of PyTorch’s dynamic autograd graph, but with
shape-typed contexts.
-/
structure Tape.Graph {α : Type} [Storage α] [CommSemiring α]
    (Δ : Type) (Γ : List Shape) (ss : SnocList Shape) where
  /-- The executable graph. -/
  toData : GraphData α Δ Γ ss
  /-- Every node satisfies its local adjoint law. -/
  isAdjoint : toData.IsAdjoint

namespace Tape.Graph

variable {α : Type} [Storage α] [CommSemiring α]
variable {Δ : Type}
variable {Γ : List Shape}

/-- The graph with no computed nodes, whose context consists only of the inputs `Γ`. -/
abbrev nil : Graph (α := α) Δ Γ .nil := ⟨.nil, trivial⟩

/-- Append one locally correct node that may use the inputs and all preceding results. -/
abbrev snoc {ss : SnocList Shape} {τ : Shape} (g : Graph (α := α) Δ Γ ss)
    (node : LawfulNode (α := α) Δ (Γ ++ ss) τ) : Graph (α := α) Δ Γ (ss.snoc τ) :=
  ⟨.snoc g.toData node.toNodeData, g.isAdjoint, node.jvp_vjp_adjoint⟩

end Tape.Graph

namespace Tape.GraphData

variable {α : Type} [Storage α] [CommSemiring α]
variable {Δ : Type}
variable {Γ : List Shape}

/--
Tape soundness at one run: where every node satisfies its adjoint law at the context that reaches
it (`GraphData.IsAdjointAt`), `GraphData.backpropCtx` at the inputs `x` and the environment `d` is
the adjoint of `GraphData.jvpCtx` there for `TensorPack.dotList`, at every tangent and seed. The
proof uses only those laws and the commutative semiring laws.
-/
theorem jvpCtx_backpropCtx_adjoint {ss : SnocList Shape} (g : GraphData α Δ Γ ss)
    (x : TensorPack α Γ)
    (d : Δ) (hg : g.IsAdjointAt x d) :
    ∀ dx seed,
      TensorPack.dotList (α := α) (g.jvpCtx x dx d) seed =
        TensorPack.dotList (α := α) dx (g.backpropCtx x d seed) := by
  induction g with
  | nil =>
    intro dx seed
    simpa [GraphData.jvpCtx, GraphData.backpropCtx_nil] using
      (TensorPack.dotList_cast_left (α := α) (h := (List.append_nil Γ).symm) (x := dx) (y := seed))
  | snoc g node ih =>
    intro dx seed
    rename_i ss τ
    obtain ⟨hg, hnode⟩ := hg
    let ctx := g.eval x d
    let dctx := g.jvpCtx x dx d
    let dy := node.jvp ctx dctx d
    let assoc : (Γ ++ ss) ++ [τ] = Γ ++ (ss.snoc τ) := SnocList.append_toList_snoc Γ ss τ
    let seed' : TensorPack α ((Γ ++ ss) ++ [τ]) :=
      Pack.cast (h := assoc.symm) seed
    let seedPrev : TensorPack α (Γ ++ ss) :=
      (Pack.unsnoc (ss := Γ ++ ss) (τ := τ) seed').1
    let seedOut : Tensor α τ :=
      (Pack.unsnoc (ss := Γ ++ ss) (τ := τ) seed').2
    have hseed :
        Pack.snoc (ss := Γ ++ ss) (τ := τ) seedPrev seedOut = seed' := by
      change Pack.snoc
        (Pack.unsnoc seed').1
        (Pack.unsnoc seed').2 = seed'
      exact Pack.snoc_unsnoc seed'
    have hjvp :
        TensorPack.dotList (α := α) ((GraphData.snoc g node).jvpCtx x dx d) seed =
          TensorPack.dotList (α := α) dctx seedPrev + Tensor.dotProduct (α := α) dy seedOut := by
      have :
          TensorPack.dotList (α := α)
              (Pack.snoc (ss := Γ ++ ss) (τ := τ) dctx dy) seed' =
            TensorPack.dotList (α := α) dctx seedPrev + Tensor.dotProduct (α := α) dy seedOut := by
        simpa [hseed] using
          (TensorPack.dotList_snoc (α := α) (ss := Γ ++ ss) (τ := τ) (x := dctx) (y := seedPrev)
            (a := dy) (b := seedOut))
      simpa [GraphData.jvpCtx, ctx, dctx, dy, seed', assoc] using
        (TensorPack.dotList_cast_left (α := α) (h := assoc)
          (x := Pack.snoc (ss := Γ ++ ss) (τ := τ) dctx dy) (y := seed)
          |>.trans this)
    have hlocal :
        Tensor.dotProduct (α := α) dy seedOut =
        TensorPack.dotList (α := α) dctx (node.vjp ctx d seedOut) := by
      simpa [dy] using (hnode dctx seedOut)
    have hadd :
        TensorPack.dotList (α := α) dctx seedPrev +
            TensorPack.dotList (α := α) dctx (node.vjp ctx d seedOut) =
          TensorPack.dotList (α := α) dctx
            (TensorPack.add (α := α) (ss := Γ ++ ss) seedPrev
              (node.vjp ctx d seedOut)) := by
      simpa using
        (TensorPack.dotList_add_right (α := α) (x := dctx) (y := seedPrev) (z := node.vjp ctx d
          seedOut)).symm
    calc
      TensorPack.dotList (α := α) ((GraphData.snoc g node).jvpCtx x dx d) seed
          = TensorPack.dotList (α := α) dctx seedPrev +
              Tensor.dotProduct (α := α) dy seedOut := hjvp
      _ = TensorPack.dotList (α := α) dctx seedPrev +
            TensorPack.dotList (α := α) dctx (node.vjp ctx d seedOut) := by
            simp [hlocal]
      _ = TensorPack.dotList (α := α) dctx
            (TensorPack.add (α := α) (ss := Γ ++ ss) seedPrev
              (node.vjp ctx d seedOut)) := by
            simp [hadd]
      _ = TensorPack.dotList (α := α) dx
            (g.backpropCtx x d
              (TensorPack.add (α := α) (ss := Γ ++ ss) seedPrev
                (node.vjp ctx d seedOut))) := by
            simpa [dctx] using
              (ih hg dx
                (TensorPack.add (α := α) (ss := Γ ++ ss) seedPrev
                  (node.vjp ctx d seedOut)))
      _ = TensorPack.dotList (α := α) dx
            ((GraphData.snoc g node).backpropCtx x d seed) := by
            simp [GraphData.backpropCtx_snoc, ctx, seed', seedPrev, seedOut]

end Tape.GraphData

namespace Tape.Graph

variable {α : Type} [Storage α] [CommSemiring α]
variable {Δ : Type}
variable {Γ : List Shape}

/--
Global tape soundness: `GraphData.backpropCtx` of `g.toData` is the adjoint of `GraphData.jvpCtx`
for `TensorPack.dotList`, at every input, tangent, environment and seed: the case of
`GraphData.jvpCtx_backpropCtx_adjoint` where the local laws hold everywhere.
-/
theorem jvpCtx_backpropCtx_adjoint {ss : SnocList Shape} (g : Graph (α := α) Δ Γ ss) :
    ∀ x dx d seed,
      TensorPack.dotList (α := α) (g.toData.jvpCtx x dx d) seed =
        TensorPack.dotList (α := α) dx (g.toData.backpropCtx x d seed) :=
  fun x dx d => g.toData.jvpCtx_backpropCtx_adjoint x d (g.isAdjoint.at x d) dx

end Tape.Graph

namespace TensorPack

variable {α : Type} [Storage α]

/-- The context `(Γ ++ extra) ++ ss` without its middle block `extra`. -/
def dropMiddle {Γ extra ss : List Shape} (x : TensorPack α ((Γ ++ extra) ++ ss)) :
    TensorPack α (Γ ++ ss) :=
  (Pack.split (ss₁ := Γ) (ss₂ := extra) (Pack.split (ss₁ := Γ ++ extra) (ss₂ := ss) x).1).1.append
    (Pack.split (ss₁ := Γ ++ extra) (ss₂ := ss) x).2

/-- The context `Γ ++ ss` with the zero block `extra` between `Γ` and `ss`: the adjoint of
`dropMiddle` for `dotList` (`dotList_insertMiddle`). -/
def insertMiddle [Zero α] {Γ ss : List Shape} (extra : List Shape) (x : TensorPack α (Γ ++ ss)) :
    TensorPack α ((Γ ++ extra) ++ ss) :=
  ((Pack.split (ss₁ := Γ) (ss₂ := ss) x).1.append (fill 0 (ss := extra))).append
    (Pack.split (ss₁ := Γ) (ss₂ := ss) x).2

variable [CommSemiring α]

/-- The pairing of two appended contexts is the sum of the pairings of their parts. -/
theorem dotList_append {ps qs : List Shape} (a c : TensorPack α ps) (b d : TensorPack α qs) :
    dotList (a.append b) (c.append d) = dotList a c + dotList b d := by
  induction ps with
  | nil =>
    cases a; cases c
    simp only [Pack.append, dotList, zero_add]
  | cons s ps ih =>
    cases a with
    | cons a as =>
      cases c with
      | cons c cs => simp only [Pack.append, dotList, ih, add_assoc]

/-- `insertMiddle` is the adjoint of `dropMiddle`: `⟪x, insertMiddle y⟫ = ⟪dropMiddle x, y⟫`. -/
theorem dotList_insertMiddle {Γ extra ss : List Shape} (x : TensorPack α ((Γ ++ extra) ++ ss))
    (y : TensorPack α (Γ ++ ss)) :
    dotList x (insertMiddle extra y) = dotList (dropMiddle x) y := by
  rw [← Pack.append_split x, ← Pack.append_split (Pack.split x).1, ← Pack.append_split y]
  simp only [dropMiddle, insertMiddle, Pack.split_append, dotList_append, dotList_zero_right,
    add_zero]

end TensorPack

namespace Tape.NodeData

variable {α : Type} [Storage α]
variable {Δ : Type}
variable {Γ ss : List Shape} {τ : Shape}

/-- `node` in a context with the block `extra` between the inputs `Γ` and the values `ss` before
it: it reads the context without that block (`TensorPack.dropMiddle`), and its VJP is zero on that
block (`TensorPack.insertMiddle`). -/
def weakenMiddle [Zero α] (extra : List Shape) (node : NodeData α Δ (Γ ++ ss) τ) :
    NodeData α Δ ((Γ ++ extra) ++ ss) τ where
  forward x d := node.forward (TensorPack.dropMiddle x) d
  jvp x dx d := node.jvp (TensorPack.dropMiddle x) (TensorPack.dropMiddle dx) d
  vjp x d δ := TensorPack.insertMiddle extra (node.vjp (TensorPack.dropMiddle x) d δ)
  validate x d := node.validate (TensorPack.dropMiddle x) d

/-- A node's adjoint law holds for the node in a context with an inserted block. -/
theorem IsAdjoint.weakenMiddle [CommSemiring α] (extra : List Shape)
    {node : NodeData α Δ (Γ ++ ss) τ} (h : node.IsAdjoint) : (node.weakenMiddle extra).IsAdjoint :=
  fun _ dx d δ => (h _ _ d δ).trans (TensorPack.dotList_insertMiddle dx _).symm

end Tape.NodeData

namespace Tape.GraphData

variable {α : Type} [Storage α]
variable {Δ : Type}
variable {Γ : List Shape}

/-- The graph `g` over the inputs `Γ ++ extra`: each node of `g` reads the context without the
block `extra` (`NodeData.weakenMiddle`) and is zero on it in the reverse pass. Nodes appended
after it can read `extra`. -/
def weakenMiddle [Zero α] (extra : List Shape) :
    {ss : SnocList Shape} → GraphData α Δ Γ ss → GraphData α Δ (Γ ++ extra) ss
  | _, .nil => .nil
  | _, .snoc g node => .snoc (weakenMiddle extra g) (node.weakenMiddle extra)

/-- The adjoint laws of a graph's nodes hold for the graph over inputs with an inserted block. -/
theorem IsAdjoint.weakenMiddle [CommSemiring α] (extra : List Shape) {ss : SnocList Shape}
    {g : GraphData α Δ Γ ss} (h : g.IsAdjoint) : (g.weakenMiddle extra).IsAdjoint := by
  induction g with
  | nil => trivial
  | snoc g node ih => exact ⟨ih h.1, h.2.weakenMiddle extra⟩

end Tape.GraphData

/-- The proof-carrying graph `g` over the inputs `Γ ++ extra` (`GraphData.weakenMiddle`). -/
def Tape.Graph.weakenMiddle {α : Type} [Storage α] [CommSemiring α] {Δ : Type}
    {Γ : List Shape} {ss : SnocList Shape} (extra : List Shape) (g : Graph (α := α) Δ Γ ss) :
    Graph (α := α) Δ (Γ ++ extra) ss :=
  ⟨g.toData.weakenMiddle extra, g.isAdjoint.weakenMiddle extra⟩

end

end TorchLean
